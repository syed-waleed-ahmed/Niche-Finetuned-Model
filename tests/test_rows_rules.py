"""Examples for scripts/rows/rules.py, which decides what a written answer may not have.

Each has an answer and what the rules must and must not find in it. The code of the examples is
parsed and never run.
"""
# ruff: noqa: E501

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyflakes")
_path = Path(__file__).parent.parent / "scripts" / "rows" / "rules.py"
_spec = importlib.util.spec_from_file_location("rows_rules", _path)
rules = importlib.util.module_from_spec(_spec)
sys.modules["rows_rules"] = rules
_spec.loader.exec_module(rules)

LEAD = "You can do it like this, and it works in every version that matters here.\n\n"


def answer(code, lead=LEAD, tail="", tag="python"):
    return f"{lead}```{tag}\n{code}\n```{tail}"


APP = "from fastapi import FastAPI\n\napp = FastAPI()\n\n"
# fmt: off
CASES = [
    # (name, given, answer, packages, text, must have, must not have)
    ("pathlib Path default", "", answer("from pathlib import Path\n\ndef f(p: Path = Path('x')):\n    return p"), None, None, [], ["Annotated", "place of its type"]),
    ("fastapi Path default", "", answer(APP + "from fastapi import Path\n\n@app.get('/i/{i}')\ndef f(i: int = Path(gt=0)):\n    return i"), None, None, ["declare parameters with Annotated"], []),
    ("Depends default", "", answer(APP + "from fastapi import Depends\n\ndef dep():\n    return 1\n\n@app.get('/')\ndef f(d: int = Depends(dep)):\n    return d"), None, None, ["declare parameters with Annotated"], []),
    ("Depends default kept from question", "from fastapi import Depends\ndef dep(): return 1\ndef f(d: int = Depends(dep)): return d", answer(APP + "from fastapi import Depends\n\ndef dep():\n    return 2\n\n@app.get('/')\ndef f(d: int = Depends(dep)):\n    return d"), None, None, [], ["declare parameters with Annotated"]),
    (".dict() in comment", "", answer(APP + "# older code called item.dict()\nx = 1"), None, None, [], [".dict()"]),
    (".dict() call", "", answer(APP + "from pydantic import BaseModel\nclass I(BaseModel):\n    a: int\nprint(I(a=1).dict())"), None, None, [".dict() is Pydantic 1"], []),
    ("dict() builtin", "", answer(APP + "x = dict(a=1)"), None, None, [], [".dict()"]),
    ("class Config", "", answer("from pydantic import BaseModel\nclass I(BaseModel):\n    a: int\n    class Config:\n        orm_mode = True"), None, None, ["class Config is Pydantic 1", "orm_mode"], []),
    ("class named Config at top", "", answer("class Config:\n    debug = True\nprint(Config.debug)"), None, None, [], ["class Config is Pydantic 1"]),
    ("regex in Query", "", answer(APP + "from typing import Annotated\nfrom fastapi import Query\n@app.get('/')\ndef f(q: Annotated[str, Query(regex='^a')]):\n    return q"), None, None, ["regex= is gone"], []),
    ("regex in a string", "", answer(APP + "x = 'Query(regex=1)'"), None, None, [], ["regex= is gone"]),
    ("validator", "", answer("from pydantic import BaseModel, validator\nclass I(BaseModel):\n    a: int\n    @validator('a')\n    def v(cls, v):\n        return v"), None, None, ["validator is Pydantic 1"], []),
    ("on_event", "", answer(APP + "@app.on_event('startup')\nasync def s():\n    pass"), None, None, ["on_event is deprecated"], []),
    ("typing Optional", "", answer("from typing import Optional\nx: Optional[int] = None"), None, None, ["not Optional"], []),
    ("Annotated[int, Depends]", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n@app.get('/')\ndef f(d: Annotated[int, Depends]):\n    return d"), None, None, ["Depends is not called"], []),
    ("Annotated[C, Depends()]", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\nclass C:\n    pass\n@app.get('/')\ndef f(d: Annotated[C, Depends()]):\n    return 1"), None, None, [], ["is not called", "declare parameters"]),
    ("Depends as type", "", answer(APP + "from fastapi import Depends\ndef dep():\n    return 1\n@app.get('/')\ndef f(d: Depends(dep)):\n    return d"), None, None, ["in the place of its type"], []),
    ("TemplateResponse old", "", answer(APP + "from fastapi import Request\nfrom fastapi.templating import Jinja2Templates\nt = Jinja2Templates(directory='t')\n@app.get('/')\ndef f(request: Request):\n    return t.TemplateResponse('a.html', {'request': request})"), None, None, ["TemplateResponse takes the request first"], []),
    ("TemplateResponse new kw", "", answer(APP + "from fastapi import Request\nfrom fastapi.templating import Jinja2Templates\nt = Jinja2Templates(directory='t')\n@app.get('/')\ndef f(request: Request):\n    return t.TemplateResponse(request=request, name='a.html', context={})"), None, None, [], ["TemplateResponse takes"]),
    ("TemplateResponse new positional", "", answer(APP + "from fastapi import Request\nfrom fastapi.templating import Jinja2Templates\nt = Jinja2Templates(directory='t')\n@app.get('/')\ndef f(request: Request):\n    return t.TemplateResponse(request, 'a.html')"), None, None, [], ["TemplateResponse takes"]),
    ("TemplateResponse name only", "", answer(APP + "from fastapi.templating import Jinja2Templates\nt = Jinja2Templates(directory='t')\n@app.get('/')\ndef f():\n    return t.TemplateResponse(name='a.html')"), None, None, ["TemplateResponse takes the request first"], []),
    ("pytest.mark.asyncio", "", answer("import pytest\n@pytest.mark.asyncio\nasync def test_a():\n    assert True"), None, None, ["pytest.mark.asyncio"], []),
    ("pytest.mark.anyio", "", answer("import pytest\n@pytest.mark.anyio\nasync def test_a():\n    assert True"), None, None, [], ["pytest.mark.asyncio"]),
    ("credentials in a dependency", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\nfrom fastapi.security import HTTPBasic, HTTPBasicCredentials\nsecurity = HTTPBasic()\ndef check(credentials: HTTPBasicCredentials):\n    return credentials.username\n@app.get('/')\ndef f(u: Annotated[str, Depends(check)]):\n    return u"), None, None, ["HTTPBasicCredentials comes from the request only with Depends"], []),
    ("credentials with Depends", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\nfrom fastapi.security import HTTPBasic, HTTPBasicCredentials\nsecurity = HTTPBasic()\n@app.get('/')\ndef f(c: Annotated[HTTPBasicCredentials, Depends(security)]):\n    return c.username"), None, None, [], ["comes from the request only"]),
    ("credentials in a plain helper", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\nfrom fastapi.security import HTTPBasic, HTTPBasicCredentials\nsecurity = HTTPBasic()\ndef name_of(c: HTTPBasicCredentials) -> str:\n    return c.username\n@app.get('/')\ndef f(c: Annotated[HTTPBasicCredentials, Depends(security)]):\n    return name_of(c)"), None, None, [], ["comes from the request only"]),
    ("form in a route without Depends", "", answer(APP + "from fastapi.security import OAuth2PasswordRequestForm\n@app.post('/token')\ndef f(form: OAuth2PasswordRequestForm):\n    return form.username"), None, None, ["OAuth2PasswordRequestForm comes from the request only"], []),
    ("jwt.decode without algorithms", "", answer("import jwt\nprint(jwt.decode('t', 'k'))"), ["jwt"], None, ["jwt.decode needs the algorithms"], []),
    ("jwt.decode with algorithms", "", answer("import jwt\nprint(jwt.decode('t', 'k', algorithms=['HS256']))"), ["jwt"], None, [], ["jwt.decode needs"]),
    ("jwt.encode().decode()", "", answer("import jwt\nprint(jwt.encode({}, 'k', algorithm='HS256').decode('utf-8'))"), ["jwt"], None, ["jwt.encode returns a str"], []),
    ("bare app", "", answer("from fastapi import FastAPI\n\napp = FastAPI()"), None, None, ["shows nothing of what the answer says"], []),
    ("app with title", "", answer("from fastapi import FastAPI\n\napp = FastAPI(title='x')"), None, None, [], ["shows nothing"]),
    ("only imports", "", answer("from fastapi import FastAPI"), None, None, ["shows nothing of what the answer says"], []),
    ("python where the part has none", "", answer(APP + "@app.get('/')\ndef f():\n    return 1"), [], "# Deploy\nUse a process manager.\n\n```console\n$ fastapi run\n```", ["has no Python code for this"], []),
    ("python where the part has some", "", answer(APP + "@app.get('/')\ndef f():\n    return 1"), [], "# X\n```Python\napp = FastAPI()\n```", [], ["has no Python code for this"]),
    ("toml where the part has no python", "", answer("[tool.fastapi]\nentrypoint = 'm:app'", tag="toml"), [], "# CLI\nSet the entrypoint.", [], ["has no Python code", "is marked", "shows nothing"]),
    ("untagged block", "", answer("fastapi run", tag=""), None, None, ["a code block is marked ''"], []),
    ("python3 tag", "", answer("x = 1", tag="python3"), None, None, ["a code block is marked 'python3'"], []),
    ("tilde fence", "", LEAD + "~~~python\nx = 1\n~~~", None, None, ["fenced with ~~~"], []),
    ("too short", "", "```python\nx = 1\n```", None, None, ["it explains nothing"], []),
    ("empty", "", "", None, None, ["it explains nothing"], []),
    ("form feed", "", answer("x = 1", lead="Use the \x0c character to cut the docstring where the schema should end.\n\n"), None, None, ["characters that cannot be shown"], []),
    ("describes again", "", answer("x = 1", tail="\n\nThis example demonstrates how to assign a value."), None, None, ["describes its code again"], []),
    ("fact matters", "", answer("x = 1", tail="\n\nThis fact matters when using it: keep it."), None, None, ["describes its code again"], []),
    ("relative import", "", answer("from .dependencies import get_token\nprint(get_token)"), ["fastapi"], None, ["from a file beside it"], []),
    ("own module of the page", "", answer("from main import app\nprint(app)"), ["main", "pytest"], None, ["imports from a file of its own: main"], []),
    ("package of the page", "", answer("import pytest\nprint(pytest)"), ["main", "pytest"], None, [], ["file of its own", "does not use here"]),
    ("foreign package", "", answer("import requests\nprint(requests)"), ["main", "pytest"], None, ["does not use here: requests"], []),
    ("foreign but in the question", "import requests\nprint(1)", answer("import requests\nprint(requests.get)"), ["pytest"], None, [], ["does not use here"]),
    ("same as question", "x = 1", answer("x = 1  # same"), None, None, ["the same as in the question"], []),
    ("the question's code with Annotated", APP + "from fastapi import Depends\n\ndef dep():\n    return 1\n\n@app.get('/')\ndef f(d: int = Depends(dep)):\n    return d", answer(APP + "from typing import Annotated\n\nfrom fastapi import Depends\n\ndef dep():\n    return 1\n\n@app.get('/')\ndef f(d: Annotated[int, Depends(dep)]):\n    return d"), None, None, ["changes only how the question's code declares parameters"], ["the same as in the question"]),
    ("the question's code with the default in Query", APP + "from fastapi import Query\n\n@app.get('/')\ndef f(q: str | None = Query(None, max_length=5)):\n    return q", answer(APP + "from typing import Annotated\n\nfrom fastapi import Query\n\n@app.get('/')\ndef f(q: Annotated[str | None, Query(max_length=5)] = None):\n    return q"), None, None, ["changes only how the question's code declares parameters"], []),
    ("the question's code with Annotated and a change", APP + "from fastapi import Depends\n\ndef dep():\n    return 1\n\n@app.get('/')\ndef f(d: int = Depends(dep)):\n    return d", answer(APP + "from typing import Annotated\n\nfrom fastapi import Depends\n\ndef dep():\n    return 1\n\n@app.get('/')\ndef f(d: Annotated[int, Depends(dep)]):\n    return d + 1"), None, None, [], ["changes only how", "the same as in the question"]),
    ("the question's code with another limit in Query", APP + "from fastapi import Query\n\n@app.get('/')\ndef f(q: str | None = Query(None, max_length=5)):\n    return q", answer(APP + "from typing import Annotated\n\nfrom fastapi import Query\n\n@app.get('/')\ndef f(q: Annotated[str | None, Query(max_length=9)] = None):\n    return q"), None, None, [], ["changes only how"]),
    ("good", "", answer(APP + "@app.get('/items/{item_id}')\nasync def read_item(item_id: int):\n    return {'item_id': item_id}", tail="\n\nThe value is converted to an int."), ["fastapi"], "```python\napp = FastAPI()\n```", [], ["", ]),
    ("undefined name", "", answer(APP + "@app.get('/')\ndef f():\n    return helper()"), None, None, ["uses names that it does not import or define"], []),
    ("unused import", "", answer("from fastapi import FastAPI, Query\n\napp = FastAPI(title='x')"), None, None, ["imports names that it does not use"], []),
    ("None in Annotated", "", answer(APP + "from typing import Annotated\n@app.get('/')\ndef f(q: Annotated[list[str], None] = []):\n    return q"), None, None, ["None in Annotated"], []),
    ("route without @", "", answer(APP + "sub = FastAPI()\n\nsub.get('/sub')\ndef read_sub():\n    return {}\n\napp.mount('/s', sub)"), None, None, ["@ is missing before sub.get"], []),
    ("a call of a client before a function", "", answer(APP + "from fastapi.testclient import TestClient\n\nclient = TestClient(app)\nclient.get('/warm')\n\ndef test_it():\n    assert client.get('/').status_code == 404"), None, None, [], ["@ is missing"]),
    ("route with @", "", answer(APP + "@app.get('/')\ndef read():\n    return {}"), None, None, [], ["@ is missing"]),
    ("terminal recording", "", answer('<font color="#D3D7CF"> INFO </font>  Waiting for application startup.', tag="console"), None, None, ["terminal recording"], []),
    ("the documentation's example", "", answer(APP + "@app.get('/')\ndef f():\n    return 1", tail="\n\nThis follows the documentation example for a first path operation."), None, None, ["mentions the documentation"], []),
    ("the command from the docs", "", answer("fastapi dev main.py", lead="Start the server in development mode. Here is the command from the docs:\n\n", tag="console"), None, None, ["mentions the documentation"], []),
    ("the pages at /docs", "", answer(APP + "@app.get('/')\ndef f():\n    return 1", tail="\n\nThe interactive documentation at `/docs` lists the path operation."), None, None, [], ["mentions the documentation"]),
    ("a guess", "", answer(APP + "@app.get('/')\ndef f():\n    return 1", tail="\n\nThe token is probably checked before the function runs."), None, "# X\n```Python\napp = FastAPI()\n```", ["it guesses (probably)"], []),
    ("a hedge of the documentation", "", answer(APP + "@app.get('/')\ndef f():\n    return 1", tail="\n\nYou will probably want to add a response model."), None, "# X\nYou would probably want a response model.\n```Python\napp = FastAPI()\n```", [], ["it guesses"]),
    ("an app that nothing uses", "", answer(APP + "def to_response(item: dict) -> dict:\n    return {'name': item['name']}"), None, None, ["makes app and nothing uses it"], []),
    ("a router that nothing uses", "", answer("from fastapi import APIRouter\n\nrouter = APIRouter()\n\ndef helper():\n    return 1"), None, None, ["makes router and nothing uses it"], []),
    ("an app with a path operation", "", answer(APP + "@app.get('/')\ndef f():\n    return 1"), None, None, [], ["nothing uses it"]),
    ("an app that a test calls and that has a path operation", "", answer(APP + "@app.get('/')\ndef f():\n    return 1\n\nfrom fastapi.testclient import TestClient\n\nclient = TestClient(app)\n\ndef test_it():\n    assert client.get('/').status_code == 200"), None, None, [], ["nothing uses it", "has no path operation"]),
    ("an app that a test calls and that has no path operation", "", answer(APP + "from fastapi.testclient import TestClient\n\nclient = TestClient(app)\n\ndef test_it():\n    assert client.get('/').status_code == 200"), None, None, ["the test calls app, which has no path operation"], ["nothing uses it"]),
    ("an app with a router that a test calls", "", answer(APP + "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n@router.get('/')\ndef f():\n    return 1\n\napp.include_router(router)\n\nfrom fastapi.testclient import TestClient\n\nclient = TestClient(app)\n\ndef test_it():\n    assert client.get('/').status_code == 200"), None, None, [], ["has no path operation"]),
    ("an app without a path operation that the documentation tests too", "", answer(APP + "from fastapi.testclient import TestClient\n\nclient = TestClient(app)\n\ndef test_it():\n    assert client.get('/').status_code == 200"), None, "Test it:\n\n```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\nfrom fastapi.testclient import TestClient\n\nclient = TestClient(app)\n\ndef test_it():\n    assert client.get('/').status_code == 200\n```", [], ["has no path operation"]),
    ("an app that a string names", "", answer("import uvicorn\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\nif __name__ == '__main__':\n    uvicorn.run('main:app', port=8000)"), ["uvicorn"], None, [], ["nothing uses it"]),
    ("an app that the question leaves alone too", APP + "def to_response(item):\n    return item", answer(APP + "def to_response(item: dict) -> dict:\n    return {'name': item['name']}"), None, None, [], ["nothing uses it"]),
    ("an app made with arguments", "", answer("from fastapi import FastAPI\n\napp = FastAPI(title='x')\n\ndef helper():\n    return 1"), None, None, [], ["nothing uses it"]),
    ("a limit on a dependency that returns", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_session():\n    return {}\n\nSessionDep = Annotated[dict, Depends(get_session, max_concurrency=5)]\n\n@app.get('/')\ndef f(session: SessionDep):\n    return 1"), None, None, ["get_session returns at once, so max_concurrency limits nothing"], []),
    ("a limit on a dependency that yields", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_session():\n    session = {}\n    try:\n        yield session\n    finally:\n        session.clear()\n\nSessionDep = Annotated[dict, Depends(get_session, max_concurrency=5)]\n\n@app.get('/')\ndef f(session: SessionDep):\n    return 1"), None, None, [], ["max_concurrency limits nothing"]),
    ("a dependency that returns, without a limit", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_settings():\n    return {}\n\n@app.get('/')\ndef f(settings: Annotated[dict, Depends(get_settings)]):\n    return 1"), None, None, [], ["max_concurrency"]),
    ("a function for FastAPI that nothing uses", "", answer("from typing import Annotated\nfrom fastapi import Query\n\ndef get_name(name: Annotated[str, Query()]):\n    return name"), None, None, ["get_name declares parameters for FastAPI and nothing uses it"], []),
    ("a dependency that a path operation uses", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends, Query\n\ndef get_name(name: Annotated[str, Query()]):\n    return name\n\n@app.get('/')\ndef f(name: Annotated[str, Depends(get_name)]):\n    return name"), None, None, [], ["declares parameters for FastAPI"]),
    ("a class whose __init__ declares them", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends, Query\n\nclass Common:\n    def __init__(self, q: Annotated[str | None, Query()] = None):\n        self.q = q\n\n@app.get('/')\ndef f(common: Annotated[Common, Depends()]):\n    return common.q"), None, None, [], ["declares parameters for FastAPI"]),
    ("a function that the documentation leaves unused too", "", answer("from typing import Annotated\nfrom fastapi import Query\n\ndef get_name(name: Annotated[str, Query()]):\n    return name"), None, "Declare it:\n\n```python\nfrom typing import Annotated\nfrom fastapi import Query\n\ndef get_name(name: Annotated[str, Query()]):\n    return name\n```", [], ["declares parameters for FastAPI"]),
    ("a function that the documentation uses", "", answer("from typing import Annotated\nfrom fastapi import Query\n\ndef get_name(name: Annotated[str, Query()]):\n    return name"), None, "Declare it:\n\n```python\nfrom typing import Annotated\nfrom fastapi import Depends, FastAPI, Query\n\napp = FastAPI()\n\ndef get_name(name: Annotated[str, Query()]):\n    return name\n\n@app.get('/')\ndef f(name: Annotated[str, Depends(get_name)]):\n    return name\n```", ["get_name declares parameters for FastAPI and nothing uses it"], []),
    ("an app that the documentation leaves unused too", "", answer("from fastapi import FastAPI\n\napp = FastAPI()\n\ndef to_response(item: dict) -> dict:\n    return {'name': item['name']}"), None, "Shape it:\n\n```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\ndef to_response(item: dict) -> dict:\n    return {'name': item['name']}\n```", [], ["nothing uses it"]),
    ("a dependency that catches around its yield and does not raise again", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_db():\n    try:\n        yield 'db'\n    except ValueError:\n        print('no')\n\n@app.get('/')\ndef f(db: Annotated[str, Depends(get_db)]):\n    return db"), None, None, ["get_db catches an exception around its yield and does not raise it again"], []),
    ("a dependency that raises again", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_db():\n    try:\n        yield 'db'\n    except ValueError:\n        print('no')\n        raise\n\n@app.get('/')\ndef f(db: Annotated[str, Depends(get_db)]):\n    return db"), None, None, [], ["does not raise it again"]),
    ("a dependency that only closes after its yield", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_db():\n    try:\n        yield 'db'\n    finally:\n        print('closed')\n\n@app.get('/')\ndef f(db: Annotated[str, Depends(get_db)]):\n    return db"), None, None, [], ["does not raise it again"]),
    ("a context manager that ends an exception", "", answer(APP + "from contextlib import contextmanager\n\n@contextmanager\ndef quiet():\n    try:\n        yield\n    except ValueError:\n        print('no')\n\n@app.get('/')\ndef f():\n    with quiet():\n        return 1"), None, None, [], ["does not raise it again"]),
    ("a dependency that the documentation shows not raising again", "", answer(APP + "from typing import Annotated\nfrom fastapi import Depends\n\ndef get_db():\n    try:\n        yield 'db'\n    except ValueError:\n        print('no')\n\n@app.get('/')\ndef f(db: Annotated[str, Depends(get_db)]):\n    return db"), None, "Do not do this:\n\n```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\nfrom typing import Annotated\nfrom fastapi import Depends\n\ndef get_db():\n    try:\n        yield 'db'\n    except ValueError:\n        print('no')\n\n@app.get('/')\ndef f(db: Annotated[str, Depends(get_db)]):\n    return db\n```", [], ["does not raise it again"]),
    ("a last sentence that announces", "", answer(APP + "@app.get('/')\ndef f():\n    return 1", tail="\n\nThe docs will show it like this."), None, None, ["its last sentence announces something"], []),
    ("a last sentence that ends with a colon", "", "Mark it as deprecated with `deprecated=True` in `Query`, and the interactive docs show it:", None, None, ["its last sentence announces something"], []),
    ("a command that the last sentence announces", "", answer("fastapi run", lead="To serve it in production, use the following command:\n\n", tag="console"), None, None, [], ["announces something"]),
    ("a sentence before the code that announces", "", answer(APP + "@app.get('/')\ndef f():\n    return 1", lead="You declare it in the decorator, like this:\n\n", tail="\n\nThe value is returned as JSON."), None, None, [], ["announces something"]),
    ("HTML that an answer returns", "", answer(APP + "from fastapi.responses import HTMLResponse\n\n@app.get('/', response_class=HTMLResponse)\ndef page():\n    return '<b>Hello</b>'"), None, None, [], ["terminal recording"]),
]
# fmt: on


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_rules(case):
    _, given, text_of_answer, packages, text, must, must_not = case
    wrong, style = rules.look_at(given, text_of_answer, packages, text)
    found = wrong + style
    for part in must:
        assert any(part in finding for finding in found), found
    if must_not == [""]:
        assert not found
    for part in must_not:
        assert not part or not any(part in finding for finding in found), found


def test_code_that_is_written_with_annotated_because_that_was_asked():
    given = (
        APP
        + "from fastapi import Depends\n\ndef dep():\n    return 1\n\n@app.get('/')\ndef f(d: int = Depends(dep)):\n    return d"
    )
    code = (
        APP
        + "from typing import Annotated\n\nfrom fastapi import Depends\n\ndef dep():\n    return 1\n\n"
    )
    code += "@app.get('/')\ndef f(d: Annotated[int, Depends(dep)]):\n    return d"
    part = "changes only how the question's code declares parameters"
    asked = rules.look_at(given, answer(code), None, None, "How do I write this with Annotated?")
    other = rules.look_at(given, answer(code), None, None, "Why do I get an error here?")
    assert not any(part in finding for finding in asked[0])
    assert any(part in finding for finding in other[0])


def test_tags_of_code_blocks():
    answer = "a\n```python\nx\n```\n```\ny\n```\n````toml\n```\n````"
    assert rules.tags(answer) == ["python", "", "toml"]


def test_the_sentence_that_an_answer_rests_on():
    said = "Then **FastAPI** calls the dependency for each request."
    row = {
        "text": f"Use `Depends` to declare it.\n\n{said}",
        "verdicts": {"support": {"support": "none"}, "steps": {"support": said.replace("*", "")}},
    }
    # Of the two sentences that the model may name, the first that the documentation has counts.
    assert rules.supported(row)
    assert rules.support(row) == said.replace("*", "")
    row["verdicts"]["support"]["support"] = "Use `Depends` to declare it."
    assert rules.support(row) == "Use `Depends` to declare it."
    row["verdicts"] = {"support": {"support": "FastAPI always calls it twice for each request."}}
    assert not rules.supported(row)


def test_sentences_that_say_more_than_the_documentation():
    part = "Use an `Enum` for the tags, so that related path operations always get the same tag."
    added = "Using an Enum for tags helps ensure consistency and reduces the risk of typos."
    question = "Can I use an Enum for tags?"
    said = rules.beyond(question, "", f"Yes. {added}\n\n```python\nx = 1\n```", part)
    # Each such sentence comes with the words that it has from nowhere.
    assert said == [(added, ["consistency", "helps", "reduces", "risk", "typos"])]
    other_words = "Yes, then related path operations always get the same tag."
    assert not rules.beyond(question, "", other_words, part)
    # What the question or the code of the answer says is from somewhere, and so is OpenTelemetry.
    answer = "Wrap it with the telemetry middleware.\n\n```python\nmiddleware = wrap(app)\n```"
    assert not rules.beyond("How do I trace with OpenTelemetry?", "", answer, "# X\nNothing here.")
    # With the question, the rules say so. Three such words can be the documentation in others.
    style = rules.look_at("", f"Yes, an Enum does it. {added}", None, part, question)[1]
    assert any("a sentence says what the documentation does not" in found for found in style)
    assert any(added in found for found in style)
    fewer = "Yes, an Enum does it. Using it for tags reduces the risk of typos."
    assert not any(
        "a sentence says" in f for f in rules.look_at("", fewer, None, part, question)[1]
    )
    assert not any(
        "a sentence says" in f for f in rules.look_at("", f"Yes. {added}", None, part)[1]
    )
