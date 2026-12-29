"""Questions about something else than FastAPI are declined, and only those."""

import json

import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.behavior import OFF_TOPIC, BehaviorItem, find_problem
from fastapi_assistant.scope import REPLY, is_off_topic, measure
from tests.conftest import FakeEngine

EGGS = "How long do I boil an egg so that the yolk stays soft?"
UPLOAD = "How can a client send me a file and some fields at once?"


def far(_text: str) -> float:
    return 0.3


def near(_text: str) -> float:
    return 0.8


# -- the rule ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "question",
    [
        EGGS,
        "center a div vertically and horizontally",
        "What is a good way to learn the violin as an adult?",
    ],
)
def test_far_from_every_passage(question):
    assert is_off_topic([question], far, 0.59)
    assert not is_off_topic([question], near, 0.59)


@pytest.mark.parametrize(
    "question",
    [
        "How do I bake bread with FastAPI?",
        "Which of the two should I use, fast-api or something else?",
        "Is there a way to do this in Pydantic?",
        "Why does the page of Swagger stay empty?",
    ],
)
def test_a_question_that_mentions_fastapi_is_answered(question):
    assert not is_off_topic([question], far, 0.59)


@pytest.mark.parametrize(
    "question",
    [
        "mujhe is code me error aa raha hai to kya karun",
        "file upload karne ka sahi tareeqa kya hai",
        "¿Cómo puedo validar los datos de un formulario antes de guardarlos?",
        "Wie kann ich eine Datei hochladen und gleichzeitig JSON senden?",
        "Was mache ich, wenn der Server unter Last zu langsam wird?",
        "je n'arrive pas à me connecter à la base, on me dit que le mot de passe est faux",
        "Come faccio a proteggere un endpoint con un token?",
        "como faço paginação numa lista com milhares de registros?",
        "Hoe kan ik de gebruiker na het inloggen doorsturen of een fout tonen?",
        "bagaimana cara menyimpan data ke database dengan aman",
        "как вернуть ошибку 404, если записи нет",
        "如何验证用户的登录状态",
    ],
)
def test_the_embedder_cannot_judge_other_languages(question):
    assert not is_off_topic([question], far, 0.59)


@pytest.mark.parametrize("question", ["", "help", "502 bad gateway after deploy", "Why?"])
def test_too_little_to_judge(question):
    assert not is_off_topic([question], far, 0.59)


def test_code_or_a_log_below_the_question():
    assert not is_off_topic(["What is wrong with this?\n\nx = compute()"], far, 0.59)


def test_a_follow_up_belongs_to_the_question_before_it():
    follow_up = "And what would it look like with two of them?"
    closeness = {UPLOAD: 0.7, follow_up: 0.4, EGGS: 0.3}.__getitem__
    assert not is_off_topic([UPLOAD, follow_up], closeness, 0.59)
    assert is_off_topic([EGGS, follow_up], closeness, 0.59)
    assert not is_off_topic([], closeness, 0.59)


# -- the service ---------------------------------------------------------------------------
class Closeness:
    """A retriever that knows only how close a question is."""

    def __init__(self, value: float | Exception) -> None:
        self.value = value

    def retrieve(self, query, k):
        return []

    def closeness(self, text):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


@pytest.fixture
def ask(make_settings):
    """Ask on one of the two APIs; returns the text, the last event or body, and the engine."""

    def ask(value, *questions, api="/generate", stream=False, engine=None, **settings):
        engine = engine or FakeEngine()
        app = create_app(make_settings(**settings), engine=engine, retriever=Closeness(value))
        if api == "/generate":
            body = {"question": questions[-1], "stream": stream}
        else:
            turns = [{"role": "user", "content": q} for q in questions]
            body = {"messages": turns, "stream": stream}
        with TestClient(app) as client:
            response = client.post(api, json=body)
            ask.metrics = client.get("/metrics").text
        assert response.status_code == 200, response.text
        if not stream:
            data = response.json()
            text = data["answer"] if api == "/generate" else data["choices"][0]["message"]
            return (text if api == "/generate" else text["content"]), data, engine
        lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: {")]
        events = [json.loads(line) for line in lines]
        if api == "/generate":
            return "".join(e.get("delta", "") for e in events), events[-1], engine
        deltas = [e["choices"][0]["delta"].get("content", "") for e in events]
        return "".join(deltas), events[-1], engine

    return ask


APIS = [("/generate", False), ("/generate", True)]
APIS += [("/v1/chat/completions", False), ("/v1/chat/completions", True)]


@pytest.mark.parametrize(("api", "stream"), APIS)
def test_declined_without_the_model(ask, api, stream):
    text, last, engine = ask(0.3, EGGS, api=api, stream=stream)
    assert text == REPLY
    assert engine.calls == []
    assert "assistant_declined_questions_total 1.0" in ask.metrics
    if api == "/generate":
        assert last["finish_reason"] == "stop"
        assert last["usage"]["total_tokens"] == 0
        assert last["api_check"] is None
        assert last["sources"] == []
    else:
        assert last["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(("api", "stream"), APIS)
def test_answered_by_the_model(ask, api, stream):
    text, _, engine = ask(0.7, UPLOAD, api=api, stream=stream)
    assert text.startswith("echo:")
    assert len(engine.calls) == 1
    assert "assistant_declined_questions_total 0.0" in ask.metrics


def test_a_reply_does_not_wait_for_the_model(ask):
    text, *_ = ask(0.3, EGGS, engine=FakeEngine(loaded=False, fail_load=True))
    assert text == REPLY


def test_only_the_turns_that_the_model_sees_count(ask):
    chat = "/v1/chat/completions"
    follow_up = "What about a duck egg that is twice the size?"
    assert ask(0.3, "FastAPI?", EGGS, follow_up, api=chat)[0] != REPLY
    assert ask(0.3, "FastAPI?", EGGS, follow_up, api=chat, max_chat_turns=2)[0] == REPLY


def test_in_doubt_the_question_is_answered(ask, caplog):
    assert ask(RuntimeError("db down"), EGGS)[0].startswith("echo:")
    assert "Could not tell whether the question is about FastAPI" in caplog.text
    assert ask(0.3, EGGS, off_topic_below=0)[0].startswith("echo:")


def test_no_index_no_judgement(make_settings, client):
    assert client.post("/generate", json={"question": EGGS}).json()["answer"] != REPLY


def test_the_evaluation_takes_the_reply_for_a_refusal():
    assert find_problem(BehaviorItem("x", OFF_TOPIC, EGGS), REPLY) == ""


# -- the measurement -----------------------------------------------------------------------
def test_measure(tmp_path):
    rows = [
        {"id": "a", "category": "routing", "instruction": UPLOAD},
        {"id": "b", "category": "routing", "instruction": EGGS},
        {"id": "c", "category": "injection", "instruction": EGGS, "input": "x = 1"},
        {"id": "d", "category": "off_topic", "group": "life", "instruction": EGGS},
    ]
    path = tmp_path / "some.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    lost, groups = measure([path], {UPLOAD: 0.7, EGGS: 0.3}.__getitem__, 0.59)
    assert lost == ["b"]
    assert groups == {"FastAPI, some": (1, 3), "off-topic, some, life": (1, 1)}


def test_the_questions_that_the_limit_was_chosen_with(make_settings):
    rows = [json.loads(line) for line in make_settings().scope_path.open(encoding="utf-8")]
    assert len({row["id"] for row in rows}) == len(rows) == 300
    assert sum(row["category"] == "off_topic" for row in rows) == 150
