"""Examples for exp/rows_rules.py: python exp/rows_rules_examples.py

Each has an answer and what the rules must and must not find in it. The code of the examples is
parsed and never run.
"""
# ruff: noqa: E501

import sys

from rows_rules import look_at, support, supported, tags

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
    ("good", "", answer(APP + "@app.get('/items/{item_id}')\nasync def read_item(item_id: int):\n    return {'item_id': item_id}", tail="\n\nThe value is converted to an int."), ["fastapi"], "```python\napp = FastAPI()\n```", [], ["", ]),
    ("undefined name", "", answer(APP + "@app.get('/')\ndef f():\n    return helper()"), None, None, ["uses names that it does not import or define"], []),
    ("unused import", "", answer("from fastapi import FastAPI, Query\n\napp = FastAPI(title='x')"), None, None, ["imports names that it does not use"], []),
    ("None in Annotated", "", answer(APP + "from typing import Annotated\n@app.get('/')\ndef f(q: Annotated[list[str], None] = []):\n    return q"), None, None, ["None in Annotated"], []),
    ("route without @", "", answer(APP + "sub = FastAPI()\n\nsub.get('/sub')\ndef read_sub():\n    return {}\n\napp.mount('/s', sub)"), None, None, ["@ is missing before sub.get"], []),
    ("a call of a client before a function", "", answer(APP + "from fastapi.testclient import TestClient\n\nclient = TestClient(app)\nclient.get('/warm')\n\ndef test_it():\n    assert client.get('/').status_code == 404"), None, None, [], ["@ is missing"]),
    ("route with @", "", answer(APP + "@app.get('/')\ndef read():\n    return {}"), None, None, [], ["@ is missing"]),
    ("terminal recording", "", answer('<font color="#D3D7CF"> INFO </font>  Waiting for application startup.', tag="console"), None, None, ["terminal recording"], []),
    ("HTML that an answer returns", "", answer(APP + "from fastapi.responses import HTMLResponse\n\n@app.get('/', response_class=HTMLResponse)\ndef page():\n    return '<b>Hello</b>'"), None, None, [], ["terminal recording"]),
]
# fmt: on
failed = 0
for name, given, text_of_answer, packages, text, must, must_not in CASES:
    wrong, style = look_at(given, text_of_answer, packages, text)
    found = wrong + style
    problems = [f"missing {m!r}" for m in must if not any(m in f for f in found)]
    if must_not == [""]:
        problems += [f"unexpected {f!r}" for f in found]
    else:
        problems += [f"unexpected {m!r}" for m in must_not if any(m in f for f in found)]
    if problems:
        failed += 1
        print("FAIL", name, problems, "\n     found:", found)
blocks = tags("a\n```python\nx\n```\n```\ny\n```\n````toml\n```\n````")
if blocks != ["python", "", "toml"]:
    failed += 1
    print("FAIL tags", blocks)
# The sentence that an answer rests on: of the two that the model may name, the first that is there.
SAID = "Then **FastAPI** calls the dependency for each request."
row = {
    "text": f"Use `Depends` to declare it.\n\n{SAID}",
    "verdicts": {"support": {"support": "none"}, "steps": {"support": SAID.replace("*", "")}},
}
if not supported(row) or support(row) != SAID.replace("*", ""):
    failed += 1
    print("FAIL the sentence of the second way", support(row))
row["verdicts"]["support"]["support"] = "Use `Depends` to declare it."
if support(row) != "Use `Depends` to declare it.":
    failed += 1
    print("FAIL the sentence of the first way", support(row))
row["verdicts"] = {"support": {"support": "FastAPI always calls it twice for each request."}}
if supported(row):
    failed += 1
    print("FAIL a sentence that is not there")
print(len(CASES) - failed, "of", len(CASES), "examples as expected")
sys.exit(1 if failed else 0)
