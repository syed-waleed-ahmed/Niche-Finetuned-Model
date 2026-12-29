"""Docs corpus processing, retrieval, and RAG wiring (fake embedder, no downloads)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import types
from pathlib import Path, PurePosixPath

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fastapi_assistant.api import create_app
from fastapi_assistant.docs_corpus import (
    DocChunk,
    DocPage,
    chunk_pages,
    clean_markdown,
    is_code,
    load_doc_pages,
    page_url,
    split_blocks,
)
from fastapi_assistant.keyword_search import KeywordIndex, words
from fastapi_assistant.retrieval import (
    LocalIndexRetriever,
    Passage,
    build_local_index,
    create_retriever,
    format_context,
)
from tests.conftest import FakeEngine


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests."""

    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def _fake_repo(tmp_path: Path) -> Path:
    docs = tmp_path / "docs" / "en" / "docs" / "tutorial"
    docs.mkdir(parents=True)
    (tmp_path / "docs_src" / "cors").mkdir(parents=True)
    (tmp_path / "docs_src" / "cors" / "tutorial001.py").write_text(
        "from fastapi.middleware.cors import CORSMiddleware\n", encoding="utf-8"
    )
    (docs / "cors.md").write_text(
        "# CORS { #cors }\n\nIntro text about cross origin resource sharing in browsers. "
        * 3
        + "\n\n## Use CORSMiddleware\n\n<!-- hidden -->Configure it:\n\n"
        "{* ../../docs_src/cors/tutorial001.py hl[2] *}\n\n/// tip | Remember\n\nOrder matters.\n\n///\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "en" / "docs" / "index.md").write_text(
        "# Home\n\n" + "FastAPI home page. " * 20, encoding="utf-8"
    )
    return tmp_path


def test_clean_markdown_resolves_includes(tmp_path):
    repo = _fake_repo(tmp_path)
    (page,) = load_doc_pages(repo)
    assert page.url == "https://fastapi.tiangolo.com/tutorial/cors/"
    assert "```python\nfrom fastapi.middleware.cors import CORSMiddleware" in page.markdown
    assert "<!--" not in page.markdown and "{*" not in page.markdown and "///" not in page.markdown
    assert "Remember:" in page.markdown
    assert page.title == "CORS"


def test_page_url():
    assert page_url(PurePosixPath("index.md")) == "https://fastapi.tiangolo.com/"
    assert page_url(PurePosixPath("tutorial/index.md")) == "https://fastapi.tiangolo.com/tutorial/"
    assert (
        page_url(PurePosixPath("advanced/events.md"))
        == "https://fastapi.tiangolo.com/advanced/events/"
    )


def test_chunking_keeps_heading_path_and_code_fences():
    code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(80)) + "\n```"
    page = DocPage(
        url="u",
        title="T",
        markdown="# T\n\nintro " * 20 + "\n\n## Section\n\n" + ("para " * 60 + "\n\n") * 6 + code,
    )
    chunks = chunk_pages([page], max_chars=500, overlap=50)
    assert len(chunks) > 3
    assert any(c.heading == "T > Section" for c in chunks)
    fenced = [c for c in chunks if "```python" in c.text]
    assert fenced and all(c.text.count("```") % 2 == 0 for c in fenced)


def test_clean_markdown_without_repo_drops_includes():
    assert clean_markdown("a {* ../../docs_src/x.py *} b") == "a  b"


def test_clean_markdown_drops_mkdocstrings_directives():
    # From the reference pages: the directive renders the API docs on the site, and
    # as retrieved text the model copied it into answers.
    page = (
        "You can import it directly from `fastapi`:\n\n"
        "::: fastapi.BackgroundTasks\n\n"
        "## `APIRouter` class\n\n"
        "::: fastapi.APIRouter\n"
        "    options:\n"
        "        members:\n"
        "            - get\n\n"
        "Text after the block stays, and so does a mid-line ::: marker."
    )
    cleaned = clean_markdown(page)
    assert "fastapi.BackgroundTasks" not in cleaned
    assert "fastapi.APIRouter" not in cleaned
    assert "options:" not in cleaned and "- get" not in cleaned
    assert cleaned.startswith("You can import it directly from `fastapi`:")
    assert "## `APIRouter` class" in cleaned
    assert cleaned.endswith("Text after the block stays, and so does a mid-line ::: marker.")


def _index(tmp_path: Path) -> Path:
    chunks = [
        DocChunk(
            "https://d/cors/",
            "CORS",
            "Use CORSMiddleware with allow_origins for cross origin requests.",
        ),
        DocChunk(
            "https://d/deps/",
            "Dependencies",
            "Declare dependencies with Depends and yield for cleanup.",
        ),
        DocChunk(
            "https://d/ws/",
            "WebSockets",
            "Accept websocket connections with websocket accept and receive_text.",
        ),
    ]
    return build_local_index(chunks, HashEmbedder(), tmp_path / "idx", {"fastapi_ref": "test"})


def test_local_index_retrieval(tmp_path):
    retriever = LocalIndexRetriever(_index(tmp_path), HashEmbedder())
    top = retriever.retrieve("how do I configure cors middleware origins", k=2)
    assert top[0].url == "https://d/cors/"
    assert top[0].score >= top[1].score
    assert retriever.meta["count"] == 3


def test_min_score_filters(tmp_path):
    retriever = LocalIndexRetriever(_index(tmp_path), HashEmbedder(), min_score=0.99)
    assert retriever.retrieve("zzz unrelated", k=3) == []


def test_format_context_budget():
    passages = [Passage("u", f"H{i}", "word " * 100, 0.9) for i in range(5)]
    ctx, used = format_context(passages, max_chars=1200)
    assert ctx.startswith("[1] H0")
    assert len(ctx) <= 1300
    assert used == {1: passages[0], 2: passages[1]}


def test_a_passage_that_does_not_fit_is_shortened_by_whole_paragraphs():
    line = "x" * 98
    full, long, dropped = (
        Passage("u", heading, "\n\n".join([line] * n), 0.9)
        for heading, n in [("Full", 5), ("Long", 5), ("Dropped", 2)]
    )
    text, used = format_context([full, long, dropped], max_chars=800)
    assert text == f"[1] Full\n{full.text}\n\n[2] Long\n{line}\n\n{line}"
    assert used == {1: full, 2: long}

    assert format_context([full, long, dropped], max_chars=100) == ("", {})
    assert format_context([], max_chars=800) == ("", {})


def test_a_code_block_is_in_the_context_whole_or_not_at_all():
    code = "```python\n" + "\n\n".join(f"value_{i} = {i}" for i in range(40)) + "\n```"
    intro = "This example shows how the values are set, one after another. " * 3
    passage = Passage("u", "Values", f"{intro}\n\n{code}\n\nAfterwards.", 0.9)
    whole, _ = format_context([passage], max_chars=2000)
    assert whole == f"[1] Values\n{passage.text}"
    text, used = format_context([passage], max_chars=600)
    assert text == f"[1] Values\n{intro}"
    assert used == {1: passage}


def test_a_passage_without_room_is_left_out_and_the_next_one_moves_up():
    first = Passage("u", "First", "a" * 500, 0.9)
    one_block = Passage("u", "One block", "b" * 900, 0.8)
    short = Passage("u", "Short", "c" * 80, 0.7)
    text, used = format_context([first, one_block, short], max_chars=800)
    assert text == f"[1] First\n{first.text}\n\n[2] Short\n{short.text}"
    assert used == {1: first, 2: short}


def test_a_source_has_its_number_from_the_prompt(make_settings):
    class Fixed:
        def retrieve(self, query, k):
            return [
                Passage("https://d/1/", "First", "a" * 500, 0.9),
                Passage("https://d/2/", "One block", "b" * 900, 0.8),
                Passage("https://d/3/", "Short", "c" * 80, 0.7),
            ]

    settings = make_settings(rag_enabled=True, rag_max_context_chars=800)
    engine = FakeEngine()
    app = create_app(settings=settings, engine=engine, retriever=Fixed())
    with TestClient(app) as client:
        body = client.post("/generate", json={"question": "How?"}).json()
    prompt = engine.calls[0]["messages"][-1]["content"]
    assert re.findall(r"^\[(\d)\] (.+)$", prompt, flags=re.M) == [("1", "First"), ("2", "Short")]
    assert [(s["number"], s["heading"]) for s in body["sources"]] == [(1, "First"), (2, "Short")]


def test_generate_with_retrieval(make_settings, tmp_path):
    engine = FakeEngine()
    retriever = LocalIndexRetriever(_index(tmp_path), HashEmbedder())
    app = create_app(settings=make_settings(rag_enabled=True), engine=engine, retriever=retriever)
    with TestClient(app) as client:
        body = client.post(
            "/generate", json={"question": "configure CORS middleware origins"}
        ).json()
        assert body["sources"][0]["url"] == "https://d/cors/"
        user_turn = engine.calls[0]["messages"][-1]["content"]
        assert user_turn.startswith("configure CORS middleware origins\n\nContext:\n[1] CORS")
        # Retrieval can be turned off per request.
        off = client.post("/generate", json={"question": "cors", "use_retrieval": False}).json()
        assert off["sources"] == []


class FixedRetriever:
    """Returns one long passage per page, as the chunker makes them."""

    def __init__(self) -> None:
        paragraph = "A paragraph of documentation about this topic, long enough to matter.\n\n"
        pages = [
            DocPage(f"https://d/{name}/", f"Page {name}", f"# Page {name}\n\n" + paragraph * 14)
            for name in ("one", "two", "three")
        ]
        chunks = [chunk_pages([page])[0] for page in pages]
        self.passages = [Passage(c.url, c.heading, c.text, 0.8) for c in chunks]

    def retrieve(self, query, k):
        return self.passages[:k]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("max_chars", "expected"),
    [(1500, ["Page one", "Page two"]), (4000, ["Page one", "Page two", "Page three"]), (100, [])],
)
def test_sources_are_the_passages_in_the_prompt(make_settings, stream, max_chars, expected):
    engine = FakeEngine()
    settings = make_settings(rag_enabled=True, rag_max_context_chars=max_chars)
    app = create_app(settings=settings, engine=engine, retriever=FixedRetriever())
    with TestClient(app) as client:
        resp = client.post("/generate", json={"question": "How?", "stream": stream})
    done = json.loads(resp.text.split("event: done\ndata: ")[1]) if stream else resp.json()
    prompt = engine.calls[0]["messages"][-1]["content"]
    assert re.findall(r"^\[\d\] (.+)$", prompt, flags=re.M) == expected
    assert [s["heading"] for s in done["sources"]] == expected


def test_chat_gets_the_same_context_as_generate(make_settings):
    engine = FakeEngine()
    app = create_app(
        settings=make_settings(rag_enabled=True), engine=engine, retriever=FixedRetriever()
    )
    with TestClient(app) as client:
        client.post("/generate", json={"question": "How?"})
        client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "How?"}]}
        )
    native, chat = (call["messages"] for call in engine.calls)
    assert chat == native
    assert chat[-1]["content"].startswith("How?\n\nContext:\n[1] Page one\n")


def test_retrieval_failure_degrades(make_settings):
    class Broken:
        def retrieve(self, query, k):
            raise RuntimeError("db down")

    engine = FakeEngine()
    app = create_app(settings=make_settings(rag_enabled=True), engine=engine, retriever=Broken())
    with TestClient(app) as client:
        resp = client.post("/generate", json={"question": "hi"})
    assert resp.status_code == 200
    assert resp.json()["sources"] == []


def test_index_loads_for_opt_in_even_when_rag_disabled(make_settings, tmp_path, monkeypatch):
    """RAG_ENABLED=false only sets the default; an available index still serves opt-ins."""
    import fastapi_assistant.api as api_module

    index_dir = _index(tmp_path)
    monkeypatch.setattr(
        api_module, "create_retriever", lambda _: LocalIndexRetriever(index_dir, HashEmbedder())
    )
    engine = FakeEngine()
    app = create_app(
        settings=make_settings(rag_enabled=False, rag_index_dir=index_dir), engine=engine
    )
    with TestClient(app) as client:
        default = client.post("/generate", json={"question": "cors middleware origins"}).json()
        opted = client.post(
            "/generate", json={"question": "cors middleware origins", "use_retrieval": True}
        ).json()
    assert default["sources"] == []
    assert opted["sources"][0]["url"] == "https://d/cors/"


def test_a_question_is_embedded_on_one_thread(make_settings, tmp_path, monkeypatch):
    """More threads take the cores from llama.cpp, which reads the prompt right afterwards."""
    asked = {}

    class TextEmbedding:
        def __init__(self, **kwargs):
            asked.update(kwargs)

        def query_embed(self, texts):
            return (HashEmbedder().embed_query(text) for text in texts)

    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding)
    )
    create_retriever(make_settings(rag_index_dir=_index(tmp_path)))
    assert asked["threads"] == 1


def test_closeness_is_the_similarity_of_the_nearest_passage(tmp_path):
    retriever = LocalIndexRetriever(_index(tmp_path), HashEmbedder())
    question = "configure CORS middleware origins"
    best = max(p.score for p in retriever.retrieve(question, 50))
    assert retriever.closeness(question) == pytest.approx(best)
    assert retriever.closeness("boil eggs softly") < best


def test_comments_in_code_are_not_headings():
    page = DocPage(
        url="u",
        title="T",
        markdown=(
            "# T\n\n## Install\n\nCreate the environment and install the package:\n\n"
            "```console\n# Create it\n$ python -m venv .venv\n## Activate it\n"
            "$ source .venv/bin/activate\n```\n\nThen run the application as shown below.\n\n"
            "````markdown\n```python\n# Not a heading either\n```\n# Still code\n````\n\n"
            "## Next\n\n" + "More text follows here. " * 5
        ),
    )
    chunks = chunk_pages([page])
    assert [c.heading for c in chunks] == ["T > Install", "T > Next"]
    assert "# Create it\n$ python -m venv .venv\n## Activate it" in chunks[0].text
    assert chunks[0].text.count("```") % 2 == 0


def test_a_page_title_is_not_taken_from_code(tmp_path: Path):
    docs = tmp_path / "docs" / "en" / "docs"
    docs.mkdir(parents=True)
    (docs / "run.md").write_text(
        "```python\n# main.py\nx = 1\n```\n\n# Run a Server\n\n" + "Some text. " * 30,
        encoding="utf-8",
    )
    assert [p.title for p in load_doc_pages(tmp_path)] == ["Run a Server"]


def _open_fences(text: str) -> list[str]:
    return [b for b in split_blocks(text) if is_code(b) and not b.rstrip().endswith("```")]


def test_no_passage_is_too_long_or_has_a_cut_code_block():
    functions = "\n\n\n".join(
        f"@app.get('/{i}')\nasync def route_{i}():\n    first = {i}\n\n    return first"
        for i in range(30)
    )
    body = "\n\n".join(f"    step_{i} = {i}" for i in range(60))
    markdown = (
        "# T\n\n## Long example\n\nThe file:\n\n```python\nimport fastapi\n\n"
        f"{functions}\n```\n\nExplained.\n\n## Long function\n\n```python\ndef one():\n{body}\n```\n\n"
        "## Data\n\n```python\n"
        + f'IMAGE = "{"A" * 900}"\n\nprint(IMAGE, "is an image in base64, shortened")\n'
        "print('one more line that is shown to the reader')\n```\n\n## Table\n\n"
        + "\n".join(f"| row {i} | {'cell ' * 10}|" for i in range(30))
        + "\n\n## One paragraph\n\n"
        + "word " * 400
    )
    chunks = chunk_pages([DocPage("u", "T", markdown)], max_chars=500, overlap=100)
    assert max(len(c.text) for c in chunks) <= 500
    assert not [c for c in chunks if _open_fences(c.text)]
    # An example is cut between two functions, and every part starts with a fence of its own.
    parts = [c.text for c in chunks if c.heading == "T > Long example"]
    assert len(parts) > 3
    assert parts[0].startswith("The file:\n\n```python\nimport fastapi")
    assert all(p.startswith("```python\n@app.get(") for p in parts[1:])
    assert "".join(parts).count("async def route_") == 30
    assert "".join(c.text for c in chunks).count("step_") == 60
    # The image data is left out, the code around it is not.
    data = "".join(c.text for c in chunks if c.heading == "T > Data")
    assert "AAAA" not in data and "is an image in base64" in data


def test_the_paragraph_before_a_code_block_is_repeated_but_code_is_not():
    code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(40)) + "\n```"
    text = "Some background. " * 12 + f"\n\nSet the values:\n\n{code}\n\nMore background. " * 2
    chunks = chunk_pages([DocPage("u", "T", text)], max_chars=520, overlap=100)
    assert [c.text.split("\n")[0] for c in chunks if "x0 = 0" in c.text] == ["Set the values:"] * 2
    assert sum(c.text.count("x39 = 39") for c in chunks) == 2


def test_a_long_example_is_reduced_to_the_lines_that_the_page_shows(tmp_path):
    source = tmp_path / "docs_src" / "big"
    source.mkdir(parents=True)
    lines = [f"line_{i} = {i}  # {'explained ' * 3}" for i in range(1, 61)]
    (source / "app.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (source / "small.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    big = clean_markdown("{* ../../docs_src/big/app.py ln[2:3,10] hl[2] *}", tmp_path)
    assert big == f"```python\n{lines[1]}\n{lines[2]}\n\n# ...\n\n{lines[9]}\n```"
    # A short one is shown complete, as a reader can run it.
    small = clean_markdown("{* ../../docs_src/big/small.py ln[2] *}", tmp_path)
    assert small == "```python\na = 1\nb = 2\nc = 3\n```"
    assert clean_markdown("{* ../../docs_src/big/app.py hl[2] *}", tmp_path).count("line_") == 60


@pytest.mark.parametrize(
    "page",
    ["_llm-test.md", "fastapi-people.md", "newsletter.md", "index.md", "reference/fastapi.md"],
)
def test_pages_that_are_not_documentation_are_left_out(tmp_path, page):
    docs = tmp_path / "docs" / "en" / "docs"
    (docs / "reference").mkdir(parents=True)
    (docs / "tutorial").mkdir()
    (docs / page).write_text("# Page\n\n" + "Some text. " * 30, encoding="utf-8")
    (docs / "tutorial" / "index.md").write_text("# T\n\n" + "Some text. " * 30, encoding="utf-8")
    assert [p.url for p in load_doc_pages(tmp_path)] == ["https://fastapi.tiangolo.com/tutorial/"]


def test_the_index_documents_the_installed_fastapi(make_settings, monkeypatch, tmp_path):
    import fastapi

    from fastapi_assistant import docs_corpus, retrieval
    from fastapi_assistant.__main__ import _rag, build_parser

    refs = []
    repo = _fake_repo(tmp_path)
    monkeypatch.setattr(
        docs_corpus, "download_fastapi_repo", lambda ref, _: refs.append(ref) or repo
    )
    monkeypatch.setattr(retrieval, "FastEmbedEmbedder", lambda *_: HashEmbedder())
    settings = make_settings(rag_index_dir=tmp_path / "index")
    assert _rag(build_parser().parse_args(["rag", "build", "--target", "local"]), settings) == 0
    assert refs == [fastapi.__version__]
    meta = json.loads((tmp_path / "index" / "meta.json").read_text(encoding="utf-8"))
    assert meta["fastapi_ref"] == fastapi.__version__


def test_a_name_counts_as_its_parts():
    found = words("GZipMiddleware(allow_origins)")
    assert found[:3] == ["gzipmiddleware", "g", "zip"]
    assert {"middleware", "allow_origins", "allow", "origins", "origin"} < set(found)
    assert "settings" in words("the settings") and "setting" in words("the settings")
    assert words("class") == ["class"]
    assert words("How do I use the HTTPException class?") == [
        "httpexception",
        "http",
        "exception",
        "class",
    ]


def test_keyword_search_prefers_the_rare_word():
    index = KeywordIndex(
        ["Set the root_path of the app", "The app, an app, every app", "Nothing about it", ""]
    )
    assert index.search("Where does the app get root_path from?", 10) == [0, 1]
    assert index.search("Where does the app get root_path from?", 1) == [0]
    assert index.search("weather", 10) == []
    assert KeywordIndex([]).search("app", 10) == []


class OneMeaning(HashEmbedder):
    """To this embedder a text about FastAPI is like any other, and nothing else is."""

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        v[1 if "cake" in text else 0] = 1.0
        return v


def test_a_rare_name_is_found_where_the_meaning_does_not_tell(tmp_path):
    chunks = [
        DocChunk(f"https://d/{i}/", f"Page {i}", f"Some settings of page {i}.") for i in range(80)
    ]
    chunks[70] = DocChunk("https://d/proxy/", "Proxy", "Pass root_path to the application.")
    index = build_local_index(chunks, OneMeaning(), tmp_path / "idx", {})
    top = LocalIndexRetriever(index, OneMeaning()).retrieve("What is root_path for?", 3)
    assert "https://d/proxy/" in [p.url for p in top[:2]]
    assert len(top) == 3


def test_words_alone_do_not_make_a_question_one_about_fastapi(tmp_path):
    chunks = [DocChunk("https://d/", "Response", "Return a response with a status code.")]
    index = build_local_index(chunks, OneMeaning(), tmp_path / "idx", {})
    retriever = LocalIndexRetriever(index, OneMeaning(), min_score=0.6)
    assert retriever.retrieve("Which status code has a response?", 3)
    assert retriever.retrieve("What is the response to a cake?", 3) == []


def test_an_example_is_not_repeated(tmp_path):
    code = "```python\napp.include_router(router)\n```"
    chunks = [
        DocChunk("https://d/", "Routers", f"Include the router.\n\n{code}"),
        DocChunk("https://d/", "Routers > Again", f"Include the router, as said.\n\n{code}"),
        DocChunk("https://d/", "Routers > Text", "Include the router before the others."),
        DocChunk("https://d/", "Routers > Text 2", "Include the router after the others."),
    ]
    index = build_local_index(chunks, HashEmbedder(), tmp_path / "idx", {})
    found = LocalIndexRetriever(index, HashEmbedder()).retrieve("Include the router", 4)
    assert len(found) == 3
    assert sum(code in p.text for p in found) == 1
