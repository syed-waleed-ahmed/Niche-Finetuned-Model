# New training rows: 163

Each was written from the documentation page that it links to.

---

## 1. How do I show my own sample JSON for the 200 response in the FastAPI docs and also describe the 404 body?

[Additional Responses in OpenAPI > Combining information](https://fastapi.tiangolo.com/advanced/additional-responses/)

Keep `response_model` for the schema and add both status codes to `responses`. FastAPI combines everything in the OpenAPI schema.

```python
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

class Ticket(BaseModel):
    id: int
    title: str

class ErrorMessage(BaseModel):
    message: str

app = FastAPI()

@app.get(
    "/tickets/{ticket_id}",
    response_model=Ticket,
    responses={
        200: {
            "description": "The requested ticket",
            "content": {
                "application/json": {"example": {"id": 1, "title": "Printer is broken"}}
            },
        },
        404: {"model": ErrorMessage, "description": "The ticket was not found"},
    },
)
def read_ticket(ticket_id: int):
    if ticket_id != 1:
        return JSONResponse(status_code=404, content={"message": "Ticket not found"})
    return {"id": 1, "title": "Printer is broken"}
```

The entries in `responses` only change the docs. FastAPI does not check the `JSONResponse`, so make sure that it matches `ErrorMessage`.

---

## 2. Can an object that stores its own settings act as a FastAPI dependency and still read query parameters?

[Advanced Dependencies > A "callable" instance](https://fastapi.tiangolo.com/advanced/advanced-dependencies/)

Yes. Give its class a `__call__` method and pass the instance to `Depends`. FastAPI reads the parameters of `__call__` like those of a normal dependency function.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()


class WordChecker:
    def __init__(self, word: str):
        self.word = word

    def __call__(self, title: str = "") -> bool:
        return self.word in title.lower()


mentions_python = WordChecker("python")
mentions_draft = WordChecker("draft")


@app.get("/books/check")
async def check_title(
    about_python: Annotated[bool, Depends(mentions_python)],
    is_draft: Annotated[bool, Depends(mentions_draft)],
):
    return {"about_python": about_python, "is_draft": is_draft}
```

You choose `word` yourself when you create the instance, and the client sends only `title` in the query string. Pass the instance (`mentions_python`), not the class.

---

## 3. How can a FastAPI route refuse callers with a 403 before it starts streaming a slow report?

[Advanced Dependencies > Dependencies with `yield`, `HTTPException`, `except` and Background Tasks > Dependencies with `yield` and `StreamingResponse`, Technical Details > Use Cases with Early Exit Code](https://fastapi.tiangolo.com/advanced/advanced-dependencies/)

Put the check into a dependency and list it in the route decorator with `dependencies=[Depends(...)]`. It runs before the route function, so its `HTTPException` is sent before `StreamingResponse` sends anything.

```python
import time

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI()
allowed_users = {1, 2}


def check_user(user_id: int):
    if user_id not in allowed_users:
        raise HTTPException(status_code=403, detail="Not authorized")


def report_lines():
    for number in range(5):
        yield f"line {number}\n"
        time.sleep(0.1)


@app.get("/report", dependencies=[Depends(check_user)])
def stream_report():
    return StreamingResponse(report_lines(), media_type="text/plain")
```

Do not put the check into the generator: when it runs, the status 200 is already on its way. In a real app, take the user from a token and not from the query string.

---

## 4. When does FastAPI close a connection from a dependency with cleanup code if the route streams its response slowly?

[Advanced Dependencies > Dependencies with `yield`, `HTTPException`, `except` and Background Tasks > Dependencies with `yield` and `StreamingResponse`, Technical Details > Use Cases with Early Exit Code](https://fastapi.tiangolo.com/advanced/advanced-dependencies/)

Only after the whole response has been sent. The code after `yield` in the dependency waits until `StreamingResponse` has delivered its last chunk.

```python
import time
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


class Connection:
    is_open = True

    def close(self):
        self.is_open = False


def get_connection():
    connection = Connection()
    try:
        yield connection
    finally:
        connection.close()


def readings(connection: Connection):
    for number in range(5):
        yield f"{number}: open={connection.is_open}\n"
        time.sleep(0.2)


@app.get("/readings")
def stream_readings(connection: Annotated[Connection, Depends(get_connection)]):
    return StreamingResponse(readings(connection), media_type="text/plain")
```

So the generator can use the connection until the end, and every line here shows `open=True`. The price is that a slow client keeps the connection occupied for the whole download.

---

## 5. My FastAPI route streams for minutes but needs the database session only for the access check. How do I free it earlier?

[Advanced Dependencies > Dependencies with `yield`, `HTTPException`, `except` and Background Tasks > Dependencies with `yield` and `StreamingResponse`, Technical Details > Use Cases with Early Exit Code](https://fastapi.tiangolo.com/advanced/advanced-dependencies/)

Call `session.close()` in the dependency that does the check. The cleanup after `yield` runs only when the stream has ended.

```python
import time
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI()


class Session:  # stands for a real one
    def get_user(self, user_id: int) -> str | None:
        return {1: "Ada"}.get(user_id)

    def close(self):
        print("closed")


def get_session():
    session = Session()
    try:
        yield session
    finally:
        session.close()


def check_user(user_id: int, session: Annotated[Session, Depends(get_session)]):
    user = session.get_user(user_id)
    session.close()
    if user is None:
        raise HTTPException(status_code=403, detail="Not authorized")


def slow_text():
    for number in range(100):
        yield f"{number}\n"
        time.sleep(1)


@app.get("/export", dependencies=[Depends(check_user)])
def export():
    return StreamingResponse(slow_text())
```

Do this only if the stream itself does not use the session.

---

## 6. My FastAPI app runs behind an HTTPS proxy, but calling /bookings redirects clients to http://localhost:8000/bookings/. How do I fix that?

[Behind a Proxy > Proxy Forwarded Headers > Redirects with HTTPS](https://fastapi.tiangolo.com/advanced/behind-a-proxy/)

FastAPI redirects `/bookings` to `/bookings/` because the route ends with a slash, and it builds the new URL from what the server knows about the request. Start the server with `--forwarded-allow-ips` so that it trusts the forwarded headers of your proxy.

```python
from fastapi import FastAPI

app = FastAPI()

# Start with: fastapi run main.py --forwarded-allow-ips="*"

@app.get("/bookings/")
def list_bookings():
    return [{"id": 1, "room": "A12"}]
```

The redirect then goes to your public address, for example `https://mysuperapp.com/bookings/`. The proxy has to pass on the original `Host` header and send `X-Forwarded-Proto`. Use `"*"` only if clients cannot reach the server without going through the proxy.

---

## 7. How can a FastAPI route find out which path prefix the proxy removed before forwarding the request?

[Behind a Proxy > Proxy with a stripped path prefix > Checking the current `root_path`](https://fastapi.tiangolo.com/advanced/behind-a-proxy/)

Read `root_path` from the ASGI scope of the request. It holds the prefix that the server was started with.

```python
from fastapi import FastAPI, Request

app = FastAPI()

# Start with: fastapi run main.py --root-path /api/v1

@app.get("/status")
def read_status(request: Request):
    prefix = request.scope.get("root_path", "")
    return {"status": "ok", "prefix": prefix}
```

With that command the response contains `"prefix": "/api/v1"`. Set the prefix on the command line: the `root_path` argument of `FastAPI()` is deprecated, because its behavior was not consistent with the server configuration.

---

## 8. Why do my FastAPI docs offer an extra server with my proxy's path prefix when I only listed sandbox and live?

[Behind a Proxy > Additional servers](https://fastapi.tiangolo.com/advanced/behind-a-proxy/)

FastAPI adds it on purpose. If the app runs with a `root_path` and you also pass your own `servers`, it inserts a server with that `root_path` at the beginning of the list.

```python
from fastapi import FastAPI

app = FastAPI(
    servers=[
        {"url": "https://sandbox.example.com", "description": "Sandbox"},
        {"url": "https://live.example.com", "description": "Live"},
    ],
)

# Start with: fastapi run main.py --root-path /api/v1

@app.get("/orders")
def list_orders():
    return [{"id": 1, "status": "open"}]
```

Started like this, the docs list `/api/v1` first and then your two servers. The first entry sends test requests to the host that serves the docs, with the prefix that your proxy expects. Without a `root_path` only your own list is shown.

---

## 9. How do I keep the path prefix of my proxy out of the server list in FastAPI's OpenAPI schema?

[Behind a Proxy > Additional servers > Disable automatic server from `root_path`](https://fastapi.tiangolo.com/advanced/behind-a-proxy/)

Set `root_path_in_servers=False` when you create the app. FastAPI then no longer adds a server entry for the `root_path`.

```python
from fastapi import FastAPI

app = FastAPI(
    servers=[
        {"url": "https://test.example.com", "description": "Test"},
        {"url": "https://api.example.com", "description": "Production"},
    ],
    root_path_in_servers=False,
)

# Start with: fastapi run main.py --root-path /api/v1

@app.get("/parcels")
def list_parcels():
    return [{"id": 7, "city": "Turin"}]
```

The schema now contains only the servers that you declare yourself. The setting changes nothing else: the app still runs with the prefix, and `request.scope["root_path"]` keeps its value.

---

## 10. My FastAPI endpoint returns thousands of sensor readings and building the JSON is slow. What is the fastest setup?

[Custom Response - HTML, Stream, File, others > JSON Responses > JSON Performance](https://fastapi.tiangolo.com/advanced/custom-response/)

Declare a Pydantic return type (a response model) and do not set `response_class` in the decorator. Pydantic then writes the JSON directly, which is the fastest way.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Reading(BaseModel):
    sensor: str
    value: float
    unit: str | None = None


@app.get("/readings")
async def list_readings() -> list[Reading]:
    return [Reading(sensor=f"s{i}", value=i * 0.5) for i in range(5000)]
```

A `response_class` in the decorator switches this direct path off, so add one only when you need another format than JSON.

---

## 11. My FastAPI route returns an HTML string, but the browser shows it as quoted text. How do I send a real page?

[Custom Response - HTML, Stream, File, others > HTML Response](https://fastapi.tiangolo.com/advanced/custom-response/)

Set `response_class=HTMLResponse` in the decorator. The string is then sent as it is with the header `Content-Type: text/html` and no longer encoded as JSON.

```python
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI()


@app.get("/opening-hours", response_class=HTMLResponse)
async def opening_hours():
    return """
    <html>
        <head><title>Opening hours</title></head>
        <body><h1>Open from 9:00 to 17:00</h1></body>
    </html>
    """
```

FastAPI also takes the media type for the documentation from `response_class`, so OpenAPI lists this response as `text/html`.

---

## 12. How can one FastAPI route send an HTML page with status 200 or an HTML error page with status 404?

[Custom Response - HTML, Stream, File, others > HTML Response > Return a `Response`](https://fastapi.tiangolo.com/advanced/custom-response/)

Return an `HTMLResponse` yourself and give it the `status_code` that fits. FastAPI sends a response object that you return without changing it.

```python
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI()

bookings = {1: "Room 12, two nights"}


@app.get("/bookings/{booking_id}")
async def show_booking(booking_id: int):
    booking = bookings.get(booking_id)
    if booking is None:
        return HTMLResponse(content="<h1>Booking not found</h1>", status_code=404)
    return HTMLResponse(content=f"<h1>{booking}</h1>", status_code=200)
```

A response that you return directly is not documented in OpenAPI, so the docs do not show `text/html` for this route. Add `response_class=HTMLResponse` to the decorator if they should.

---

## 13. My FastAPI route streams generated bytes forever and keeps running after the client has left. How do I make it stoppable?

[Custom Response - HTML, Stream, File, others > Available responses > `StreamingResponse`](https://fastapi.tiangolo.com/advanced/custom-response/)

Put an `await` into the async generator that you give to `StreamingResponse`. An async task can only be cancelled when it reaches an `await`, so a loop with nothing but `yield` may keep running.

```python
import asyncio
import os
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


async def noise() -> AsyncIterator[bytes]:
    while True:
        yield os.urandom(1024)
        await asyncio.sleep(0)


@app.get("/noise")
async def stream_noise():
    return StreamingResponse(noise(), media_type="application/octet-stream")
```

`asyncio.sleep(0)` does not wait for any time. It only gives the event loop a chance to handle the cancellation, which matters most for large or endless streams.

---

## 14. Standard Python dataclasses do not check types. What happens if a FastAPI client sends text for a float field?

[Using Dataclasses](https://fastapi.tiangolo.com/advanced/dataclasses/)

The client gets a 422 error. FastAPI uses Pydantic to convert a standard dataclass to Pydantic's own kind of dataclass, so the request body is validated like a Pydantic model.

```python
from dataclasses import dataclass

from fastapi import FastAPI

@dataclass
class Reading:
    sensor: str
    value: float
    unit: str | None = None

app = FastAPI()

@app.post("/readings")
def create_reading(reading: Reading):
    return reading
```

A body such as `{"sensor": "roof", "value": "warm"}` is rejected before your function runs. Serialization and the API docs work as well. Your own code is not checked: `Reading("roof", "warm")` still creates an object without an error.

---

## 15. How do I return authors with a nested list of books from FastAPI using dataclasses, with an empty list as the default?

[Using Dataclasses > Dataclasses in Nested Data Structures](https://fastapi.tiangolo.com/advanced/dataclasses/)

Use one dataclass as the item type of a list in the other and set the outer one as `response_model`. `field(default_factory=list)` gives each author a new empty list.

```python
from dataclasses import field

from fastapi import FastAPI
from pydantic.dataclasses import dataclass

@dataclass
class Book:
    title: str
    year: int | None = None

@dataclass
class Author:
    name: str
    books: list[Book] = field(default_factory=list)

app = FastAPI()

@app.get("/authors", response_model=list[Author])
def list_authors():
    return [
        {"name": "Jane Austen", "books": [{"title": "Emma", "year": 1815}]},
        {"name": "New Author"},
    ]
```

`pydantic.dataclasses` is a drop-in replacement for the standard module, and `field` still comes from `dataclasses`. The route can return plain dicts: FastAPI converts them, so the second author gets `"books": []`.

---

## 16. My FastAPI endpoint gets a file as base64 text in JSON, but the bytes field still contains the encoded text. Why?

[JSON with Bytes as Base64 > Pydantic `bytes`](https://fastapi.tiangolo.com/advanced/json-base64-bytes/)

By default Pydantic only turns the JSON string into bytes and does not decode base64. Set `val_json_bytes` to `base64` in the model config.

```python
from fastapi import FastAPI
from pydantic import BaseModel

class DocumentIn(BaseModel):
    filename: str
    content: bytes

    model_config = {"val_json_bytes": "base64"}

app = FastAPI()

@app.post("/documents")
def upload_document(document: DocumentIn):
    return {"filename": document.filename, "size": len(document.content)}
```

`document.content` now holds the decoded bytes, so `{"filename": "a.txt", "content": "aGVsbG8="}` gives a size of 5. The setting only affects input. To send bytes as base64 in a response, the model needs `ser_json_bytes` as well.

---

## 17. How do I send a small binary signature image inside a FastAPI JSON response as base64?

[JSON with Bytes as Base64 > Pydantic `bytes` for Output Data](https://fastapi.tiangolo.com/advanced/json-base64-bytes/)

Use a `bytes` field and set `ser_json_bytes` to `base64` in the model config. Pydantic then encodes the bytes when the JSON response is created.

```python
from fastapi import FastAPI
from pydantic import BaseModel

class Signature(BaseModel):
    signer: str
    image: bytes

    model_config = {"ser_json_bytes": "base64"}

app = FastAPI()
PNG_START = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])  # demo data

@app.get("/signature")
def read_signature() -> Signature:
    return Signature(signer="Ada", image=PNG_START)
```

Give the model the raw bytes and do not call `base64.b64encode()` yourself, otherwise the data is encoded twice. Without the setting Pydantic writes bytes as UTF-8 text, which fails for most images.

---

## 18. Clients upload a short audio clip as base64 JSON and download it later. Can one FastAPI model handle both directions?

[JSON with Bytes as Base64 > Pydantic `bytes` for Input and Output Data](https://fastapi.tiangolo.com/advanced/json-base64-bytes/)

Yes. Set both options in the model config: `val_json_bytes` decodes the base64 string of the request, and `ser_json_bytes` encodes the bytes again for the response.

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

class Clip(BaseModel):
    title: str
    audio: bytes

    model_config = {"val_json_bytes": "base64", "ser_json_bytes": "base64"}

app = FastAPI()
clips: dict[int, Clip] = {}

@app.put("/clips/{clip_id}")
def save_clip(clip_id: int, clip: Clip) -> Clip:
    clips[clip_id] = clip
    return clip

@app.get("/clips/{clip_id}")
def read_clip(clip_id: int) -> Clip:
    if clip_id not in clips:
        raise HTTPException(status_code=404, detail="Clip not found")
    return clips[clip_id]
```

In your own code `clip.audio` is always raw bytes; only the JSON contains base64. If you set just one of the options, only that direction uses base64.

---

## 19. How can a FastAPI dependency open a resource once at startup and close it at shutdown instead of for each request?

[Lifespan Dependencies > Share an HTTP client across requests](https://fastapi.tiangolo.com/advanced/lifespan/)

Pass `scope="lifespan"` to `Depends()`. FastAPI runs the dependency once at startup, all requests share its value, and the code after `yield` runs at shutdown.

```python
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, FastAPI
from httpx import AsyncClient

app = FastAPI()


def weather_url() -> str:
    return "https://weather.example.com"


async def weather_client(
    base_url: Annotated[str, Depends(weather_url, scope="lifespan")],
) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(base_url=base_url) as client:
        yield client


WeatherClient = Annotated[AsyncClient, Depends(weather_client, scope="lifespan")]


@app.get("/forecast/{city}")
async def read_forecast(city: str, client: WeatherClient):
    response = await client.get("/forecast", params={"city": city})
    response.raise_for_status()
    return response.json()
```

A dependency with this scope can only use others that also have `scope="lifespan"`, like `weather_url` here.

---

## 20. I already have an async context manager that loads and frees my ML model. How do I connect it to FastAPI?

[Lifespan Dependencies > Use a lifespan context manager](https://fastapi.tiangolo.com/advanced/lifespan/)

Pass the function to the `lifespan` argument of `FastAPI()`. The code before `yield` runs at startup, before the first request, and the code after `yield` runs at shutdown.

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

models = {}


def estimate_price(area: float) -> float:
    return area * 3200


@asynccontextmanager
async def model_lifespan(app: FastAPI) -> AsyncIterator[None]:
    models["price"] = estimate_price
    yield
    models.clear()


app = FastAPI(lifespan=model_lifespan)


@app.get("/estimate")
async def estimate(area: float):
    return {"price": models["price"](area)}
```

The function has to accept the app as its argument. This suits a handler that you already have or that a library provides. For new code FastAPI recommends lifespan dependencies, which routes use through `Depends()`.

---

## 21. Can FastAPI itself send clients that connect with plain `http://` or `ws://` to the encrypted address?

[Advanced Middleware > `HTTPSRedirectMiddleware`](https://fastapi.tiangolo.com/advanced/middleware/)

Yes, add `HTTPSRedirectMiddleware`. It redirects every request that uses `http` or `ws` to the same address with `https` or `wss`.

```python
from fastapi import FastAPI
from fastapi.middleware.httpsredirect import HTTPSRedirectMiddleware

app = FastAPI()

app.add_middleware(HTTPSRedirectMiddleware)


@app.get("/account")
async def read_account():
    return {"plan": "basic"}
```

The middleware only redirects. The certificate has to be set up in your server or proxy. If a proxy handles HTTPS and forwards plain HTTP, the app must learn the original scheme from the forwarded headers, or it redirects every request again.

---

## 22. How can a FastAPI route take a notification address from the client next to its JSON body and check that it is a URL?

[OpenAPI Callbacks > The normal **FastAPI** app](https://fastapi.tiangolo.com/advanced/openapi-callbacks/)

Declare the JSON body as a Pydantic model and add a query parameter with the Pydantic type `HttpUrl`. FastAPI keeps them apart by type: the model is the body, the single value comes from the query string.

```python
from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI()


class PrintJob(BaseModel):
    id: str
    title: str | None = None
    pages: int


@app.post("/print-jobs/")
def create_print_job(job: PrintJob, callback_url: HttpUrl | None = None):
    notify = str(callback_url) if callback_url else None
    return {"id": job.id, "notify": notify}
```

A client calls `POST /print-jobs/?callback_url=https://shop.example.com/done`. A value that is not a valid http or https URL gets a 422 response. FastAPI does not call the address for you, so your own code has to send that request later.

---

## 23. Where do I describe requests that my FastAPI app sends to other servers, so that they do not become endpoints of my own API?

[OpenAPI Callbacks > Write the callback documentation code > Create a callback `APIRouter`](https://fastapi.tiangolo.com/advanced/openapi-callbacks/)

Put them in a separate `APIRouter` that you never pass to `include_router()`. It only holds the documentation, and the route that causes the request refers to it with `callbacks`.

```python
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI()


class Shipment(BaseModel):
    id: str
    address: str


class DeliveryUpdate(BaseModel):
    delivered: bool


delivery_callbacks = APIRouter()


@delivery_callbacks.post("{$callback_url}/shipments/{$request.body.id}")
def delivery_update(body: DeliveryUpdate):
    pass


@app.post("/shipments/", callbacks=delivery_callbacks.routes)
def create_shipment(shipment: Shipment, callback_url: HttpUrl):
    return {"id": shipment.id}
```

One such router can hold several callbacks. FastAPI never runs these functions, so `pass` is enough. Sending the real request stays the job of your own code.

---

## 24. My FastAPI service reports exam results to a school's server. How do I document the JSON I send and the reply I expect?

[OpenAPI Callbacks > Write the callback documentation code > Create the callback *path operation*](https://fastapi.tiangolo.com/advanced/openapi-callbacks/)

Write that request as a normal path operation on a separate `APIRouter`. Its body parameter describes what you send, and `response_model` describes what the school's server should answer.

```python
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI()


class Exam(BaseModel):
    id: str
    student: str


class ExamResult(BaseModel):
    score: int
    passed: bool


class ResultReceived(BaseModel):
    ok: bool


result_callbacks = APIRouter()


@result_callbacks.post(
    "{$callback_url}/exams/{$request.body.id}", response_model=ResultReceived
)
def exam_result(body: ExamResult):
    pass


@app.post("/exams/", callbacks=result_callbacks.routes)
def submit_exam(exam: Exam, callback_url: HttpUrl):
    return {"id": exam.id}
```

The path is an OpenAPI expression: `{$callback_url}` stands for the query parameter of `/exams/` and `{$request.body.id}` for the `id` in its body. The function only documents the request, it does not send it.

---

## 25. Integrators give my payment route a URL that I call later. How do I make that outgoing call visible in the FastAPI docs?

[OpenAPI Callbacks > Write the callback documentation code > Add the callback router](https://fastapi.tiangolo.com/advanced/openapi-callbacks/)

Describe the call in its own `APIRouter` and pass the `.routes` of that router to the `callbacks` parameter of your payment route.

```python
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI()


class Payment(BaseModel):
    id: str
    amount: float


class PaymentEvent(BaseModel):
    paid: bool


class EventReceived(BaseModel):
    ok: bool


payment_callbacks = APIRouter()


@payment_callbacks.post(
    "{$callback_url}/payments/{$request.body.id}", response_model=EventReceived
)
def payment_event(body: PaymentEvent):
    pass


@app.post("/payments/", callbacks=payment_callbacks.routes)
def create_payment(payment: Payment, callback_url: HttpUrl):
    return {"id": payment.id, "status": "pending"}
```

Pass `payment_callbacks.routes` and not the router itself. Swagger UI then shows the call under `POST /payments/`, so integrators see what their own server must accept. It is documentation only: your code still has to send the request.

---

## 26. Can Sphinx still read the parameter notes in my FastAPI route docstring if Swagger UI should show only the introduction?

[Path Operation Advanced Configuration > Advanced description from docstring](https://fastapi.tiangolo.com/advanced/path-operation-advanced-configuration/)

Yes. Put `\f` (a form feed character) into the docstring after the introduction. FastAPI cuts the OpenAPI description at this point, and Sphinx still finds the rest in the docstring.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Booking(BaseModel):
    guest: str
    nights: int = 1


@app.post("/bookings/", summary="Create a booking")
async def create_booking(booking: Booking) -> Booking:
    """
    Create a booking for one guest.

    - **guest**: name of the guest
    - **nights**: length of the stay
    \f
    :param booking: The validated request body.
    :returns: The stored booking.
    """
    return booking
```

Do not write it as a raw docstring with an `r` in front. There `\f` is just a backslash and a letter, and nothing is cut.

---

## 27. Where can I store machine-readable metadata, such as the owning team, for a single FastAPI route so other tools can read it?

[Path Operation Advanced Configuration > OpenAPI Extra > OpenAPI Extensions](https://fastapi.tiangolo.com/advanced/path-operation-advanced-configuration/)

Put it into the OpenAPI schema of the route with the `openapi_extra` argument of the decorator. Such custom keys are called OpenAPI extensions, and their names start with `x-`.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get(
    "/invoices/",
    openapi_extra={"x-owner-team": "billing", "x-on-call": "billing-alerts"},
)
async def read_invoices():
    return [{"invoice_id": 1, "total": 99.5}]


@app.get("/rooms/", openapi_extra={"x-owner-team": "booking"})
async def read_rooms():
    return [{"room_id": 12}]
```

Other tools find the keys in `/openapi.json` at exactly this operation. Swagger UI shows them at the bottom of the operation, so do not put secrets there.

---

## 28. My FastAPI route reads the raw body with its own parser. How do I still describe the expected JSON in the docs?

[Path Operation Advanced Configuration > OpenAPI Extra > Custom OpenAPI *path operation* schema](https://fastapi.tiangolo.com/advanced/path-operation-advanced-configuration/)

Describe the body yourself with `openapi_extra`: add a `requestBody` with the JSON Schema to the route decorator. FastAPI merges it into the OpenAPI schema of this route.

```python
import json

from fastapi import FastAPI, HTTPException, Request

app = FastAPI()

ORDER_SCHEMA = {
    "type": "object",
    "required": ["sku", "amount"],
    "properties": {
        "sku": {"type": "string"},
        "amount": {"type": "integer"},
    },
}


@app.post(
    "/orders/",
    openapi_extra={
        "requestBody": {
            "content": {"application/json": {"schema": ORDER_SCHEMA}},
            "required": True,
        }
    },
)
async def create_order(request: Request):
    raw_body = await request.body()
    try:
        order = json.loads(raw_body)
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid JSON")
    return {"size": len(raw_body), "order": order}
```

This is documentation only. FastAPI does not check the body against the schema, so your parser has to do it.

---

## 29. Our devices send TOML instead of JSON. How can a FastAPI route validate it with a Pydantic model and document it?

[Path Operation Advanced Configuration > OpenAPI Extra > Custom OpenAPI content type](https://fastapi.tiangolo.com/advanced/path-operation-advanced-configuration/)

Read the raw body from `Request`, parse it yourself and pass the result to `model_validate()`. Document the content type with `openapi_extra`.

```python
import tomllib

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ValidationError

app = FastAPI()


class Config(BaseModel):
    name: str
    interval: int


body_docs = {
    "content": {"application/toml": {"schema": Config.model_json_schema()}},
    "required": True,
}


@app.post("/configs/", openapi_extra={"requestBody": body_docs})
async def create_config(request: Request) -> Config:
    raw_body = await request.body()
    try:
        data = tomllib.loads(raw_body.decode())
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid TOML")
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        errors = e.errors(include_url=False, include_input=False)
        raise HTTPException(status_code=422, detail=errors)
```

Because the route takes only `Request`, FastAPI does not try to read the body as JSON.

---

## 30. If a FastAPI dependency and the endpoint both change the success status code, which one does the client get?

[Response - Change Status Code > Use a `Response` parameter](https://fastapi.tiangolo.com/advanced/response-change-status-code/)

The one that was set last. The endpoint runs after its dependencies, so its value wins. Both set `status_code` on a parameter of type `Response`.

```python
from fastapi import Depends, FastAPI, Response, status

app = FastAPI()

FREE_ROOMS = {"101", "102"}


def accepted_by_default(response: Response) -> None:
    response.status_code = status.HTTP_202_ACCEPTED


@app.post("/bookings/{room}", dependencies=[Depends(accepted_by_default)])
def book_room(room: str, response: Response):
    if room in FREE_ROOMS:
        FREE_ROOMS.remove(room)
        response.status_code = status.HTTP_201_CREATED
        return {"room": room, "state": "booked"}
    return {"room": room, "state": "waiting list"}
```

A free room gives 201 from the endpoint. Otherwise the 202 of the dependency stays. FastAPI takes the code from this temporary response and still applies a `response_model` to the object that you return.

---

## 31. What is the fastest way to turn a large list of Pydantic objects into a JSON response in FastAPI?

[Return a Response Directly > How a Response Model Works](https://fastapi.tiangolo.com/advanced/response-directly/)

Declare the list as the return type (or `response_model`) and return the objects directly. Pydantic then creates the JSON bytes in Rust, which is much faster than doing it in Python.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Reading(BaseModel):
    sensor: str
    value: float
    unit: str = "celsius"


readings = [Reading(sensor=f"s{n}", value=n / 10) for n in range(10_000)]


@app.get("/readings/")
async def read_readings() -> list[Reading]:
    return readings
```

Do not call `jsonable_encoder` or build a `JSONResponse` yourself, because that is the slower way. With a declared type FastAPI uses neither of them and puts the bytes from Pydantic into a `Response` with the media type `application/json`.

---

## 32. How do I add a header to a FastAPI response and still return an object that is filtered by the response model?

[Response Headers > Use a `Response` parameter](https://fastapi.tiangolo.com/advanced/response-headers/)

Declare a parameter of type `Response` and set the header on it. Then return your object as usual, not the `response` itself.

```python
from fastapi import FastAPI, Response
from pydantic import BaseModel

app = FastAPI()


class Guest(BaseModel):
    name: str
    room: int


@app.get("/guests/{guest_id}", response_model=Guest)
def read_guest(guest_id: int, response: Response):
    response.headers["X-Data-Source"] = "front-desk"
    return {"name": "Rosa", "room": 101, "internal_note": "late checkout"}
```

FastAPI copies the headers from this temporary response into the final one, and `response_model` still removes `internal_note`. A dependency can declare a `Response` parameter too and set headers for every route that uses it.

---

## 33. My FastAPI route builds and returns its own JSON response object. How do I send the content language with it?

[Response Headers > Return a `Response` directly](https://fastapi.tiangolo.com/advanced/response-headers/)

Pass a dict to the `headers` argument when you create the `JSONResponse`.

```python
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()


@app.get("/greeting")
def read_greeting():
    content = {"message": "Buongiorno"}
    headers = {"Content-Language": "it-IT", "X-Text-Version": "3"}
    return JSONResponse(content=content, headers=headers)
```

The other response classes, for example `HTMLResponse` and `PlainTextResponse`, take the same argument. `fastapi.responses` offers the classes of `starlette.responses` for convenience, so an import from Starlette works as well.

---

## 34. How do I require an 'invoices' permission on one FastAPI route while another route only needs a valid login?

[OAuth2 scopes > Global view](https://fastapi.tiangolo.com/advanced/security/oauth2-scopes/)

Use `Security()` with `scopes` on the stricter route and plain `Depends()` on the other. The shared dependency reads the required scopes from `SecurityScopes`.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import OAuth2PasswordBearer, SecurityScopes

app = FastAPI()
bearer = OAuth2PasswordBearer(tokenUrl="token")
TOKENS = {"token-ana": ["invoices"], "token-bob": []}  # demo data

def check_token(needed: SecurityScopes, token: Annotated[str, Depends(bearer)]):
    if token not in TOKENS:
        raise HTTPException(401, "Invalid token", {"WWW-Authenticate": "Bearer"})
    if not set(needed.scopes) <= set(TOKENS[token]):
        raise HTTPException(403, "Not enough permissions")
    return token

@app.get("/invoices")
def list_invoices(token: Annotated[str, Security(check_token, scopes=["invoices"])]):
    return [{"id": 1}]

@app.get("/status")
def read_status(token: Annotated[str, Depends(check_token)]):
    return {"status": "ok"}
```

`/status` requires no scopes, so any valid token is enough.

---

## 35. How do I block deactivated accounts and also require a 'reports' permission with one parameter in my FastAPI route?

[OAuth2 scopes > JWT token with scopes](https://fastapi.tiangolo.com/advanced/security/oauth2-scopes/)

Check the account in a second dependency and request it with `Security()` and `scopes`. The inner dependency receives these scopes.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import OAuth2PasswordBearer, SecurityScopes

app = FastAPI()
bearer = OAuth2PasswordBearer(tokenUrl="token")
USERS = {"token-ana": {"active": True, "scopes": ["reports"]}}  # demo data

def get_user(needed: SecurityScopes, token: Annotated[str, Depends(bearer)]):
    if token not in USERS:
        raise HTTPException(401, "Invalid token", {"WWW-Authenticate": "Bearer"})
    if not set(needed.scopes) <= set(USERS[token]["scopes"]):
        raise HTTPException(403, "Missing permission")
    return USERS[token]

def active_user(user: Annotated[dict, Depends(get_user)]):
    if not user["active"]:
        raise HTTPException(400, "Inactive user")
    return user

@app.get("/reports")
def reports(user: Annotated[dict, Security(active_user, scopes=["reports"])]):
    return [{"id": 1}]
```

The permission is checked before the status.

---

## 36. Environment variables are always strings. How do I get my page size as an int with a fallback in FastAPI?

[Settings and Environment Variables > Pydantic `Settings` > Use the `settings`](https://fastapi.tiangolo.com/advanced/settings/)

Declare it in a class based on `BaseSettings` from the package `pydantic-settings`. It reads the environment variable, converts it to the declared type and uses the default if the variable is not set.

```python
from fastapi import FastAPI
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Library API"
    page_size: int = 50


settings = Settings()
app = FastAPI()


@app.get("/books")
async def list_books():
    books = [f"Book {number}" for number in range(1, 201)]
    return {"app": settings.app_name, "books": books[: settings.page_size]}
```

Start the app with `PAGE_SIZE=20` to change the value. A field without a default is required: if its variable is missing, creating `Settings()` fails and the app does not start.

---

## 37. Where should I create the settings object when several files of my FastAPI project need the same values?

[Settings and Environment Variables > Settings in another module](https://fastapi.tiangolo.com/advanced/settings/)

Create it once in a module of its own, for example `config.py`, and import that object in every file that needs it. This block shows the two files one after the other.

```python
# File config.py
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Clinic API"
    max_appointments: int = 20


settings = Settings()


# File main.py, which begins with: from .config import settings
from fastapi import FastAPI

app = FastAPI()


@app.get("/info")
async def info():
    return {
        "app_name": settings.app_name,
        "max_appointments": settings.max_appointments,
    }
```

Put an empty `__init__.py` into the folder with both files. The folder is then a package, and `from .config import settings` works.

---

## 38. How do I write a FastAPI test that shows a route really returns the contact address from my configuration?

[Settings and Environment Variables > Settings in a dependency > Settings and testing](https://fastapi.tiangolo.com/advanced/settings/)

Load the settings through a dependency. In the test, set a replacement in `app.dependency_overrides` that returns settings with a known value, and check that this value is in the response.

```python
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    contact_email: str


def get_settings() -> Settings:
    return Settings()


app = FastAPI()


@app.get("/contact")
async def contact(settings: Annotated[Settings, Depends(get_settings)]):
    return {"email": settings.contact_email}


def get_test_settings() -> Settings:
    return Settings(contact_email="test@example.com")


def test_contact():
    app.dependency_overrides[get_settings] = get_test_settings
    response = TestClient(app).get("/contact")
    app.dependency_overrides.clear()
    assert response.json() == {"email": "test@example.com"}
```

The key is the original function `get_settings`, not its result.

---

## 39. My local configuration for FastAPI is in a dotenv file. How do I make my settings class read it?

[Settings and Environment Variables > Reading a `.env` file > Read settings from `.env`](https://fastapi.tiangolo.com/advanced/settings/)

Set `env_file` in the `model_config` of the class with `SettingsConfigDict`. The fields are then filled from that file.

```python
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    shop_name: str = "My shop"
    support_email: str


@lru_cache
def get_settings() -> Settings:
    return Settings()


app = FastAPI()


@app.get("/about")
async def about(settings: Annotated[Settings, Depends(get_settings)]):
    return {"shop": settings.shop_name, "support": settings.support_email}
```

The file `.env` has lines such as `SUPPORT_EMAIL=help@example.com`, and its path is relative to the folder where you start the app. `model_config` only configures Pydantic and does not become a setting.

---

## 40. My FastAPI route yields the raw lines of a log. Does anything change for the client if I leave out the return type?

[Stream Data > A `StreamingResponse` with `yield` > No Annotation](https://fastapi.tiangolo.com/advanced/stream-data/)

No. With `response_class=StreamingResponse` FastAPI sends what you yield as it is, without JSON conversion and without Pydantic. A return type would only help your editor and other tools.

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

LOG = """service started
sensor 4 offline
sensor 4 online"""


@app.get("/logs/today", response_class=StreamingResponse)
async def stream_log():
    for line in LOG.splitlines():
        yield line + "\n"
```

It also means that you are responsible for the exact data: `splitlines()` removes the line breaks, so the code adds them again. Keep the `response_class`, because without it FastAPI sends the yielded values as JSON Lines.

---

## 41. My FastAPI route streams a song in chunks, but players cannot tell what type of data arrives. How do I fix that?

[Stream Data > A Custom `PNGStreamingResponse`](https://fastapi.tiangolo.com/advanced/stream-data/)

Create a subclass of `StreamingResponse` that sets `media_type`, and use it as the `response_class` of the route. FastAPI then sends the matching `Content-Type` header.

```python
from collections.abc import AsyncIterable

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

SONG = b"ID3" + bytes(200_000)  # stands for real audio data
CHUNK_SIZE = 64 * 1024


class MP3StreamingResponse(StreamingResponse):
    media_type = "audio/mpeg"


@app.get("/songs/demo", response_class=MP3StreamingResponse)
async def stream_song() -> AsyncIterable[bytes]:
    for start in range(0, len(SONG), CHUNK_SIZE):
        yield SONG[start : start + CHUNK_SIZE]
```

A plain `StreamingResponse` has no media type, so the header is missing. You can use the same class for every route that streams MP3 data.

---

## 42. How can I try out a FastAPI route that streams a file when I do not have a real file yet?

[Stream Data > A Custom `PNGStreamingResponse` > Simulate a File](https://fastapi.tiangolo.com/advanced/stream-data/)

Use `io.BytesIO`. It is a file-like object that lives only in memory, so you can open it in a `with` block and loop over it like a real file.

```python
from collections.abc import AsyncIterable
from io import BytesIO

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

REPORT = b"room,guests\n101,2\n102,1\n"


class CSVStreamingResponse(StreamingResponse):
    media_type = "text/csv"


def open_report() -> BytesIO:
    return BytesIO(REPORT)


@app.get("/reports/rooms", response_class=CSVStreamingResponse)
async def stream_report() -> AsyncIterable[bytes]:
    with open_report() as report:
        for chunk in report:
            yield chunk
```

Later you only change `open_report()` so that it opens the real file in binary mode. Reading from disk can block the event loop, so declare the route with `def` and `Iterable[bytes]` at that point.

---

## 43. Reading a video from a slow network drive in my async FastAPI streaming route makes other requests wait. What is the simplest fix?

[Stream Data > A Custom `PNGStreamingResponse` > Files and Async](https://fastapi.tiangolo.com/advanced/stream-data/)

Declare the route with `def` instead of `async def`. FastAPI then runs it on a threadpool worker, so the slow reads no longer block the event loop.

```python
from collections.abc import Iterable

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

CHUNK_SIZE = 1024 * 1024


class MP4StreamingResponse(StreamingResponse):
    media_type = "video/mp4"


@app.get("/videos/intro", response_class=MP4StreamingResponse)
def stream_intro() -> Iterable[bytes]:
    with open("intro.mp4", "rb") as video:
        while chunk := video.read(CHUNK_SIZE):
            yield chunk
```

The return type changes too: `Iterable[bytes]` instead of `AsyncIterable[bytes]`. Normal file objects have no `await video.read()` and no `async for`, so `async def` brings no advantage here.

---

## 44. Does my main FastAPI app keep its own routes when I attach a second app to it?

[Sub Applications - Mounts > Mounting a **FastAPI** application > Top-level application](https://fastapi.tiangolo.com/advanced/sub-applications/)

Yes. The main app is a normal `FastAPI()` app with its own path operations, and `app.mount()` only adds the second app under one path.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/status")
def read_status():
    return {"status": "ok"}


partner_api = FastAPI()


@partner_api.get("/orders")
def list_orders():
    return [{"order": 1}, {"order": 2}]


app.mount("/partner", partner_api)
```

The main app still answers `/status`, and the second app answers `/partner/orders`. Each app has its own docs page: `/docs` shows only the main routes, and `/partner/docs` shows the others.

---

## 45. Does an app that runs inside another FastAPI app need a special class or setup?

[Sub Applications - Mounts > Mounting a **FastAPI** application > Sub-application](https://fastapi.tiangolo.com/advanced/sub-applications/)

No. It is a standard `FastAPI()` app with its own path operations. Only the call of `mount()` on the main app makes it a sub-application.

```python
from fastapi import FastAPI

billing = FastAPI(title="Billing")


@billing.get("/invoices")
def list_invoices():
    return [{"invoice": "INV-1", "total": 120.5}]


app = FastAPI(title="Shop")


@app.get("/products")
def list_products():
    return [{"product": "Lamp", "price": 35.0}]


app.mount("/billing", billing)
```

The invoices are now at `/billing/invoices`. Because `billing` is a complete app, you can also start or test it alone, and then the same route is at `/invoices`.

---

## 46. How do I serve a separate FastAPI admin app under `/admin` of my existing app?

[Sub Applications - Mounts > Mounting a **FastAPI** application > Mount the sub-application](https://fastapi.tiangolo.com/advanced/sub-applications/)

Call `app.mount("/admin", admin_app)` on the existing app. Every request with a path below `/admin` then goes to the admin app.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/books")
def list_books():
    return ["Dune", "Emma"]


admin_app = FastAPI()


@admin_app.get("/loans")
def list_loans():
    return [{"book": "Dune", "member": 7}]


app.mount("/admin", admin_app)
```

Write the paths of the admin app without the prefix. Its route `/loans` is reached at `/admin/loans`, while `@admin_app.get("/admin/loans")` would end up at `/admin/admin/loans`.

---

## 47. How can my tests give several FastAPI routes fixed paging values without changing the routes?

[Testing Dependencies with Overrides > Overriding dependencies during testing > Use the `app.dependency_overrides` attribute](https://fastapi.tiangolo.com/advanced/testing-dependencies/)

Replace the shared dependency in `app.dependency_overrides`. FastAPI then calls your replacement in every route that uses the original.

```python
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

app = FastAPI()


async def get_paging(skip: int = 0, limit: int = 100):
    return {"skip": skip, "limit": limit}


@app.get("/books/")
async def read_books(paging: Annotated[dict, Depends(get_paging)]):
    return {"paging": paging}


@app.get("/authors/")
async def read_authors(paging: Annotated[dict, Depends(get_paging)]):
    return {"paging": paging}


async def fixed_paging():
    return {"skip": 5, "limit": 10}


app.dependency_overrides[get_paging] = fixed_paging
client = TestClient(app)


def test_fixed_paging():
    for path in ("/books/", "/authors/"):
        response = client.get(path, params={"limit": 50})
        assert response.json()["paging"] == {"skip": 5, "limit": 10}
```

The key is the original function, not its name as a string. The replacement has no `limit` parameter, so `limit=50` has no effect.

---

## 48. After a FastAPI test replaced a dependency with a fake, how do I put the original back?

[Testing Dependencies with Overrides > Overriding dependencies during testing > Use the `app.dependency_overrides` attribute](https://fastapi.tiangolo.com/advanced/testing-dependencies/)

Set `app.dependency_overrides` to an empty dict. That removes all overrides, and FastAPI calls the original dependencies again.

```python
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

app = FastAPI()


def check_key(key: str = ""):
    if key != "secret":
        raise HTTPException(status_code=401, detail="Wrong key")


@app.get("/archive", dependencies=[Depends(check_key)])
async def read_archive():
    return {"files": 3}


client = TestClient(app)


def test_archive_with_fake_check():
    app.dependency_overrides[check_key] = lambda: None
    try:
        assert client.get("/archive").status_code == 200
    finally:
        app.dependency_overrides = {}


def test_archive_is_protected():
    assert client.get("/archive").status_code == 401
```

Without the reset the fake would stay active, and the second test would get a 200. An override also works for a dependency in a decorator, as here, or in `include_router()`.

---

## 49. How can a test check the first message that my FastAPI WebSocket sends right after a client connects?

[Testing WebSockets](https://fastapi.tiangolo.com/advanced/testing-websockets/)

Open the connection with `websocket_connect()` of the `TestClient` in a `with` statement and read the message with `receive_json()`.

```python
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

app = FastAPI()

@app.websocket("/alerts")
async def alerts(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_json({"type": "welcome", "open_alerts": 0})
    await websocket.close()

def test_welcome_message():
    client = TestClient(app)
    with client.websocket_connect("/alerts") as websocket:
        message = websocket.receive_json()
    assert message == {"type": "welcome", "open_alerts": 0}
```

Run it with `pytest`; you do not need a running server. It is the same `TestClient` that you use for normal routes, so one test file can cover both.

---

## 50. How do I store the IP address of the person who books a room in my FastAPI route?

[Using the Request Directly > Use the `Request` object directly](https://fastapi.tiangolo.com/advanced/using-request-directly/)

Add a parameter with the type `Request` and read `request.client.host`. FastAPI passes the current request to that parameter.

```python
from fastapi import FastAPI, Request

app = FastAPI()

bookings: list[dict[str, str | int | None]] = []


@app.post("/rooms/{room_id}/bookings", status_code=201)
def book_room(room_id: int, guest: str, request: Request):
    ip = request.client.host if request.client else None
    booking = {"room_id": room_id, "guest": guest, "ip": ip}
    bookings.append(booking)
    return booking
```

You can declare other parameters next to it as usual: `room_id` and `guest` are still validated and documented. Behind a proxy, this is the address of the proxy unless your server is set up to trust the forwarded headers.

---

## 51. How can I try out my FastAPI WebSocket in a browser without building a separate frontend?

[WebSockets > WebSockets client > In production](https://fastapi.tiangolo.com/advanced/websockets/)

Let the app serve a small HTML page with `HTMLResponse`. Its JavaScript opens the WebSocket and shows the answers.

```python
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

app = FastAPI()

page = """
<!DOCTYPE html>
<input id="text">
<button onclick="ws.send(document.getElementById('text').value)">Send</button>
<ul id="log"></ul>
<script>
  const ws = new WebSocket("ws://localhost:8000/ws");
  ws.onmessage = (event) => {
    const line = document.createElement("li");
    line.textContent = event.data;
    document.getElementById("log").appendChild(line);
  };
</script>
"""


@app.get("/")
async def index():
    return HTMLResponse(page)


@app.websocket("/ws")
async def echo(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            text = await websocket.receive_text()
            await websocket.send_text(f"Server got: {text}")
    except WebSocketDisconnect:
        print("browser left")
```

Open `http://localhost:8000/` to try it. Use such a page for experiments, not in production.

---

## 52. My FastAPI WebSocket answers only the first message and then closes. How do I keep it answering?

[WebSockets > WebSockets client > In production](https://fastapi.tiangolo.com/advanced/websockets/)

Receive and send inside a `while True` loop after `accept()`. The connection ends when the route function returns, so without a loop it is over after one message.

```python
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()


@app.websocket("/ws/support")
async def support_chat(websocket: WebSocket):
    await websocket.accept()
    count = 0
    try:
        while True:
            question = await websocket.receive_text()
            count += 1
            await websocket.send_text(f"Message {count} was: {question}")
    except WebSocketDisconnect:
        print(f"client left after {count} messages")
```

The loop does not block other clients, because `await websocket.receive_text()` gives control back while it waits. It ends with `WebSocketDisconnect` when the client closes the connection.

---

## 53. How do I show live sensor values from FastAPI in an HTML page without reloading the page?

[WebSockets > Create a `websocket`](https://fastapi.tiangolo.com/advanced/websockets/)

Let the page open a WebSocket and add every message to the page in `ws.onmessage`. The FastAPI route sends a new value whenever there is one.

```python
import asyncio
import random

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

app = FastAPI()

page = """
<!DOCTYPE html>
<h1>Temperature</h1>
<ul id="values"></ul>
<script>
  const ws = new WebSocket("ws://localhost:8000/ws");
  ws.onmessage = (event) => {
    const item = document.createElement("li");
    item.appendChild(document.createTextNode(event.data));
    document.getElementById("values").appendChild(item);
  };
</script>
"""


@app.get("/")
async def index():
    return HTMLResponse(page)


@app.websocket("/ws")
async def temperatures(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_text(f"{random.uniform(18, 24):.1f} C")
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        print("browser left")
```

`createTextNode` adds the message as plain text, so HTML inside it is not executed.

---

## 54. Can a FastAPI WebSocket receive binary frames from a camera and answer with JSON?

[WebSockets > Await for messages and send messages](https://fastapi.tiangolo.com/advanced/websockets/)

Yes. A WebSocket can receive and send binary, text and JSON data, and you can mix them. Use `receive_bytes()` for the frames and `send_json()` for the answers.

```python
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()


@app.websocket("/ws/camera")
async def camera(websocket: WebSocket):
    await websocket.accept()
    frames = 0
    try:
        while True:
            frame = await websocket.receive_bytes()
            frames += 1
            await websocket.send_json({"frame": frames, "size": len(frame)})
    except WebSocketDisconnect:
        print(f"camera sent {frames} frames")
```

Text works the same way with `receive_text()` and `send_text()`. The method has to fit the message: `receive_bytes()` expects a binary message, so the camera must not send text to this route.

---

## 55. Old clients of my FastAPI service expect a 403 when the bearer token is missing, but they get a 401. How do I change that?

[Use Old 403 Authentication Error Status Codes](https://fastapi.tiangolo.com/how-to/authentication-error-status-code/)

FastAPI now uses 401 by default. To get the 403 back, create a subclass of `HTTPBearer` and override its method `make_not_authenticated_error()`. Use the subclass as your security dependency.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

app = FastAPI()


class HTTPBearer403(HTTPBearer):
    def make_not_authenticated_error(self) -> HTTPException:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Not authenticated"
        )


Credentials = Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer403())]


@app.get("/invoices/")
def list_invoices(credentials: Credentials):
    return {"scheme": credentials.scheme, "invoices": []}
```

The method must return the exception and not raise it, because FastAPI raises it for you. The class only checks that a bearer token was sent, so you still have to verify the token itself.

---

## 56. Can I hide the schema and the docs of a deployed FastAPI app by changing only an environment variable?

[Conditional OpenAPI > Conditional OpenAPI from settings and env vars](https://fastapi.tiangolo.com/how-to/conditional-openapi/)

Yes. Read `openapi_url` from a settings class and pass it to `FastAPI()`. An empty value turns the schema off, and the docs pages with it.

```python
from fastapi import FastAPI
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openapi_url: str = "/openapi.json"


settings = Settings()

app = FastAPI(openapi_url=settings.openapi_url)


@app.get("/rooms")
def read_rooms():
    return [{"room_id": 12, "free": True}]
```

Start the deployed app with `OPENAPI_URL= uvicorn main:app`, and `/openapi.json`, `/docs` and `/redoc` return 404. Without the variable the default applies and the docs are there. Your routes stay reachable, so this does not replace authentication.

---

## 57. Can I use one Pydantic model for both the POST body and the list that a GET route returns in FastAPI?

[Separate OpenAPI Schemas for Input and Output or Not > Pydantic Models for Input and Output](https://fastapi.tiangolo.com/how-to/separate-openapi-schemas/)

Yes. Use the model as the parameter type of the POST route and `list[Plant]` as the return type of the GET route. A field with a default value works in both places.

```python
from fastapi import FastAPI
from pydantic import BaseModel

class Plant(BaseModel):
    name: str
    note: str | None = None

app = FastAPI()
plants: list[Plant] = []

@app.post("/plants")
def add_plant(plant: Plant) -> Plant:
    plants.append(plant)
    return plant

@app.get("/plants")
def list_plants() -> list[Plant]:
    return plants
```

FastAPI validates the body with the model, and it also documents and checks the returned list with it. Clients may leave `note` out of the body; the list then shows it as `null`.

---

## 58. Which part of `note: str | None = None` makes the field optional in my FastAPI request body?

[Separate OpenAPI Schemas for Input and Output or Not > Pydantic Models for Input and Output > Model for Input](https://fastapi.tiangolo.com/how-to/separate-openapi-schemas/)

The default value does. A body field with a default is not required, so clients can leave it out and the docs do not mark it as required.

```python
from fastapi import FastAPI
from pydantic import BaseModel

class Delivery(BaseModel):
    address: str
    note: str | None = None  # may be left out
    phone: str | None  # must be sent, but may be null

app = FastAPI()

@app.post("/deliveries")
def create_delivery(delivery: Delivery):
    return delivery
```

`str | None` on its own only allows the value `null`. Without `= None`, as with `phone` here, a request that leaves the field out gets a 422 error.

---

## 59. If my FastAPI route returns an object without setting an optional field, is that key missing in the JSON?

[Separate OpenAPI Schemas for Input and Output or Not > Pydantic Models for Input and Output > Model for Output](https://fastapi.tiangolo.com/how-to/separate-openapi-schemas/)

No. The field has a default value in the model, so the object has that value and the response contains the key.

```python
from fastapi import FastAPI
from pydantic import BaseModel

class Sensor(BaseModel):
    name: str
    location: str | None = None

app = FastAPI()

@app.get("/sensors")
def list_sensors() -> list[Sensor]:
    return [
        Sensor(name="north", location="Roof"),
        Sensor(name="south"),
    ]
```

The second sensor arrives as `{"name": "south", "location": null}`. Clients can always expect `location` in the response, although they may leave it out when the same model is used as a request body.

---

## 60. Our partners cannot regenerate their SDK yet. How do I stop FastAPI from documenting one model as two different schemas?

[Separate OpenAPI Schemas for Input and Output or Not > Do not Separate Schemas](https://fastapi.tiangolo.com/how-to/separate-openapi-schemas/)

Create the app with `separate_input_output_schemas=False`. FastAPI then uses the same schema for a model in requests and in responses.

```python
from decimal import Decimal

from fastapi import FastAPI
from pydantic import BaseModel

class Invoice(BaseModel):
    customer: str
    total: Decimal
    note: str | None = None

app = FastAPI(separate_input_output_schemas=False)

@app.post("/invoices")
def create_invoice(invoice: Invoice) -> Invoice:
    return invoice

@app.get("/invoices")
def list_invoices() -> list[Invoice]:
    return [Invoice(customer="Rossi", total=Decimal("99.90"))]
```

The setting was added in FastAPI 0.102.0. It is meant for exactly this case, where generated client code must not change yet. You can remove it once your partners are able to update their SDK.

---

## 61. My FastAPI order route makes clients wait while it writes a receipt. How can it answer first and write afterwards?

[Background Tasks > Using `BackgroundTasks`](https://fastapi.tiangolo.com/tutorial/background-tasks/)

Add a parameter of type `BackgroundTasks` to the route and register the slow function with `add_task()`. FastAPI runs it after the response has been sent.

```python
from fastapi import BackgroundTasks, FastAPI

app = FastAPI()


def write_receipt(order_id: int, total: float) -> None:
    with open("receipts.txt", mode="a") as receipts:
        receipts.write(f"Order {order_id}: {total:.2f}\n")


@app.post("/orders/{order_id}/pay")
async def pay_order(order_id: int, total: float, background_tasks: BackgroundTasks):
    background_tasks.add_task(write_receipt, order_id, total)
    return {"order_id": order_id, "status": "paid"}
```

You do not create the object yourself. FastAPI recognizes the type `BackgroundTasks`, creates the object and passes it to your function.

---

## 62. Should the function that FastAPI runs after the response be `def` or `async def` when it writes to a file?

[Background Tasks > Create a task function](https://fastapi.tiangolo.com/tutorial/background-tasks/)

Use a normal `def`. A function for `BackgroundTasks` can be either, and FastAPI handles both correctly, but a normal file write has nothing to `await`.

```python
from fastapi import BackgroundTasks, FastAPI

app = FastAPI()


def log_entry(badge: str, door: str) -> None:
    with open("entries.txt", mode="a") as entries:
        entries.write(f"{badge} opened {door}\n")


@app.post("/doors/{door}/open")
async def open_door(door: str, badge: str, background_tasks: BackgroundTasks):
    background_tasks.add_task(log_entry, badge, door)
    return {"door": door, "open": True}
```

Choose `async def` when the task awaits something, for example a call with an async HTTP client. A blocking write inside `async def` would hold up all other requests while it runs.

---

## 63. How do I pass arguments to a function that FastAPI should run after it has sent the response?

[Background Tasks > Add the background task](https://fastapi.tiangolo.com/tutorial/background-tasks/)

Give them to `BackgroundTasks.add_task()`: first the function, then its positional arguments in order, then any keyword arguments.

```python
from fastapi import BackgroundTasks, FastAPI

app = FastAPI()


def notify_guest(email: str, room: int, language: str = "en") -> None:
    with open("outbox.txt", mode="a") as outbox:
        outbox.write(f"[{language}] {email}: room {room} is booked\n")


@app.post("/rooms/{room}/bookings")
async def book_room(room: int, email: str, background_tasks: BackgroundTasks):
    background_tasks.add_task(notify_guest, email, room, language="nl")
    return {"room": room, "booked": True}
```

Pass `notify_guest` without parentheses. `add_task(notify_guest(email, room))` would call the function at once, before the response is sent.

---

## 64. How can I log the search term of several FastAPI routes after the response, without repeating that code in each route?

[Background Tasks > Dependency Injection](https://fastapi.tiangolo.com/tutorial/background-tasks/)

Do it in a dependency. A dependency can have a `BackgroundTasks` parameter too, so it can add the task for every route that uses it.

```python
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI

app = FastAPI()


def write_log(term: str) -> None:
    with open("searches.txt", mode="a") as log:
        log.write(f"{term}\n")


def search_term(background_tasks: BackgroundTasks, q: str | None = None) -> str | None:
    if q:
        background_tasks.add_task(write_log, q)
    return q


SearchTerm = Annotated[str | None, Depends(search_term)]


@app.get("/books")
async def find_books(q: SearchTerm):
    return {"kind": "books", "q": q}


@app.get("/authors")
async def find_authors(q: SearchTerm):
    return {"kind": "authors", "q": q}
```

If a route also declares `BackgroundTasks`, it gets the same object. All tasks are merged and run after the response.

---

## 65. If I move my booking endpoints out of the main FastAPI object into their own module, do I lose options such as tags?

[Bigger Applications - Multiple Files > `APIRouter` > *Path operations* with `APIRouter`](https://fastapi.tiangolo.com/tutorial/bigger-applications/)

No. Declare them on an `APIRouter`, which works like a small `FastAPI` object. Its decorators take the same options, for example `tags`, `responses` and `dependencies`.

```python
from fastapi import APIRouter, FastAPI, HTTPException

# routers/bookings.py
router = APIRouter()

BOOKINGS = {1: "Room 101", 2: "Room 204"}


@router.get("/bookings/", tags=["bookings"])
async def list_bookings():
    return BOOKINGS


@router.get(
    "/bookings/{booking_id}",
    tags=["bookings"],
    responses={404: {"description": "Booking not found"}},
)
async def read_booking(booking_id: int):
    if booking_id not in BOOKINGS:
        raise HTTPException(status_code=404, detail="Booking not found")
    return {"room": BOOKINGS[booking_id]}


# main.py
app = FastAPI()
app.include_router(router)
```

The endpoints become part of the API only after `app.include_router(router)`. In a real project the first part is in its own file and `main.py` imports it.

---

## 66. All routes of my FastAPI router share a tag and a 404 description. How do I give one route an extra tag and a 403?

[Bigger Applications - Multiple Files > Another module with `APIRouter` > Import the dependencies](https://fastapi.tiangolo.com/tutorial/bigger-applications/)

Set `tags` and `responses` on that single route as well. FastAPI adds them to the values of the `APIRouter`, it does not replace them.

```python
from fastapi import APIRouter, FastAPI, HTTPException

router = APIRouter(
    prefix="/rooms",
    tags=["rooms"],
    responses={404: {"description": "Room not found"}},
)

ROOMS = {"101": "free", "102": "closed"}


@router.get("/")
async def list_rooms():
    return ROOMS


@router.put(
    "/{number}",
    tags=["staff"],
    responses={403: {"description": "Room cannot be changed"}},
)
async def free_room(number: str):
    if number not in ROOMS:
        raise HTTPException(status_code=404, detail="Room not found")
    if ROOMS[number] == "closed":
        raise HTTPException(status_code=403, detail="Room cannot be changed")
    ROOMS[number] = "free"
    return {"number": number, "state": "free"}


app = FastAPI()
app.include_router(router)
```

The PUT route now has the tags `rooms` and `staff` and documents both 403 and 404. `responses` only changes the docs, so the function still has to raise the errors.

---

## 67. I import the variable `router` from two FastAPI modules, but only the endpoints of the second module work. What is wrong?

[Bigger Applications - Multiple Files > The main `FastAPI` > Avoid name collisions](https://fastapi.tiangolo.com/tutorial/bigger-applications/)

The second import overwrites the first, because both variables have the name `router`. Import the modules instead, with `from .routers import guests, rooms`, and include `rooms.router` and `guests.router`.

```python
from fastapi import APIRouter, FastAPI

# routers/rooms.py (in its own file this variable is called `router`)
rooms_router = APIRouter(prefix="/rooms", tags=["rooms"])


@rooms_router.get("/")
async def list_rooms():
    return [{"number": 101}]


# routers/guests.py (this one is called `router` too)
guests_router = APIRouter(prefix="/guests", tags=["guests"])


@guests_router.get("/")
async def list_guests():
    return [{"name": "Rosa"}]


# main.py (with separate files: rooms.router and guests.router)
app = FastAPI()
app.include_router(rooms_router)
app.include_router(guests_router)
```

The code shows everything in one file, so the two routers need different names. With separate files each module can keep its own `router`, because the module name tells them apart.

---

## 68. Can I define a few endpoints directly on the main FastAPI app while the others are in routers, and still get one docs page?

[Bigger Applications - Multiple Files > The main `FastAPI` > Include a *path operation*](https://fastapi.tiangolo.com/tutorial/bigger-applications/)

Yes. Use `@app.get()` and the other decorators as usual. These endpoints work together with everything that you add with `app.include_router()`.

```python
from fastapi import APIRouter, FastAPI

router = APIRouter(prefix="/sensors", tags=["sensors"])


@router.get("/")
async def list_sensors():
    return [{"id": 1, "place": "roof"}]


app = FastAPI(title="Weather station")
app.include_router(router)


@app.get("/")
async def root():
    return {"message": "Weather station API"}
```

A router is not mounted as a separate, isolated application. Its path operations become part of the same OpenAPI schema, so `/docs` lists `/` and `/sensors/` together.

---

## 69. How can FastAPI reject a book whose nested cover object contains a malformed link?

[Body - Nested Models > Special types and validation](https://fastapi.tiangolo.com/tutorial/body-nested-models/)

Declare the link in the nested model as Pydantic's `HttpUrl` instead of `str`. FastAPI then checks that the string is a valid URL.

```python
from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI()


class Cover(BaseModel):
    url: HttpUrl
    artist: str


class Book(BaseModel):
    title: str
    cover: Cover | None = None


@app.put("/books/{book_id}")
async def update_book(book_id: int, book: Book):
    return {"book_id": book_id, "book": book}
```

A value like `"cover.jpg"` gives a 422 error that points to `cover` and `url`, and the OpenAPI schema documents the field as a URL. Only the form of the address is checked, not whether the image exists.

---

## 70. How does a FastAPI route accept a booking with any number of guests, each with a name and an age?

[Body - Nested Models > Attributes with lists of submodels](https://fastapi.tiangolo.com/tutorial/body-nested-models/)

Write a model for one guest and use it as the element type of a list in the booking model: `guests: list[Guest]`.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Guest(BaseModel):
    name: str
    age: int


class Booking(BaseModel):
    room: str
    guests: list[Guest]


@app.post("/bookings/")
async def create_booking(booking: Booking):
    adults = [guest.name for guest in booking.guests if guest.age >= 18]
    return {"room": booking.room, "adults": adults}
```

The client sends `{"room": "12", "guests": [{"name": "Ada", "age": 36}]}`. FastAPI converts and validates every guest, so in the route you work with `Guest` objects. For an optional list write `guests: list[Guest] | None = None`.

---

## 71. Is there a limit to how deep a FastAPI request body can be nested, like an order with parcels with articles?

[Body - Nested Models > Deeply nested models](https://fastapi.tiangolo.com/tutorial/body-nested-models/)

No, you can nest Pydantic models as deeply as you need. Write one model per level and use it as a type in the level above.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Article(BaseModel):
    sku: str
    amount: int = 1


class Parcel(BaseModel):
    weight_kg: float
    articles: list[Article]


class Order(BaseModel):
    customer: str
    note: str | None = None
    parcels: list[Parcel]


@app.post("/orders/")
async def create_order(order: Order):
    total = sum(a.amount for p in order.parcels for a in p.articles)
    return {"customer": order.customer, "articles": total}
```

The route declares only `Order`. FastAPI validates all levels below it and shows the whole structure in the docs.

---

## 72. My client posts a bare JSON array of readings without an object around it. How do I declare that in FastAPI?

[Body - Nested Models > Bodies of pure lists](https://fastapi.tiangolo.com/tutorial/body-nested-models/)

Declare the route parameter itself as a list of your model: `readings: list[Reading]`. You do not need a model around it.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Reading(BaseModel):
    sensor: str
    value: float


@app.post("/readings/")
async def create_readings(readings: list[Reading]):
    highest = max((reading.value for reading in readings), default=None)
    return {"stored": len(readings), "highest": highest}
```

The body is then just `[{"sensor": "a1", "value": 20.5}, {"sensor": "b2", "value": 19}]`. FastAPI validates every element, and each one is a `Reading` object in the route. An empty array is valid too.

---

## 73. How do I add a calculated gross amount to the fields of a JSON body before my FastAPI route returns them?

[Request Body > Use the model](https://fastapi.tiangolo.com/tutorial/body/)

Read the values as attributes of the model, turn the model into a dict with `model_dump()` and add the new key to it.

```python
from fastapi import FastAPI
from pydantic import BaseModel

class Invoice(BaseModel):
    customer: str
    net: float
    vat: float | None = None

app = FastAPI()

@app.post("/invoices")
def create_invoice(invoice: Invoice):
    data = invoice.model_dump()
    if invoice.vat is not None:
        data["gross"] = invoice.net + invoice.vat
    return data
```

For `{"customer": "Rossi", "net": 100, "vat": 22}` the response also contains `"gross": 122.0`. Check the optional field with `is not None`, because a simple `if invoice.vat` would also skip a valid value of `0`.

---

## 74. My FastAPI endpoint reads five separate cookies and its signature gets too long. How do I shorten it?

[Cookie Parameter Models > Cookies with a Pydantic Model](https://fastapi.tiangolo.com/tutorial/cookie-param-models/)

Declare the cookies as fields of one Pydantic model and use the model as a single parameter with `Cookie()`.

```python
from typing import Annotated

from fastapi import Cookie, FastAPI
from pydantic import BaseModel

app = FastAPI()


class ShopCookies(BaseModel):
    session_id: str
    language: str = "en"
    currency: str = "EUR"
    theme: str | None = None
    campaign: str | None = None


@app.get("/cart")
async def read_cart(cookies: Annotated[ShopCookies, Cookie()]):
    return {"session": cookies.session_id, "currency": cookies.currency}
```

FastAPI takes the value of each field from the cookie with the same name. Fields without a default are required, so a request without `session_id` gets a 422 response.

---

## 75. My FastAPI endpoint answers 422 as soon as an analytics script sets its own cookie in the browser. Why, and how do I fix it?

[Cookie Parameter Models > Forbid Extra Cookies](https://fastapi.tiangolo.com/tutorial/cookie-param-models/)

Your cookie model probably has `model_config = {"extra": "forbid"}`. With it, every cookie that is not a field of the model is an error. Add the new cookie as an optional field, or remove the setting.

```python
from typing import Annotated

from fastapi import Cookie, FastAPI
from pydantic import BaseModel

app = FastAPI()


class SiteCookies(BaseModel):
    model_config = {"extra": "forbid"}

    session_id: str
    analytics_id: str | None = None  # set by the analytics script


@app.get("/account")
async def read_account(cookies: Annotated[SiteCookies, Cookie()]):
    return {"session": cookies.session_id}
```

Any other unknown cookie still gives an error, so keep `forbid` only if you really want to restrict the cookies. Without this setting FastAPI ignores cookies that are not in the model.

---

## 76. New visitors have no theme and language cookies yet. How do I let my FastAPI route accept both cookies or none of them?

[Cookie Parameter Models > Optional Cookie Parameter Models](https://fastapi.tiangolo.com/tutorial/cookie-param-models/)

Put both cookies into one Pydantic model as required fields and make the whole model optional, with `| None` and the default `None`.

```python
from typing import Annotated

from fastapi import Cookie, FastAPI
from pydantic import BaseModel

app = FastAPI()


class Preferences(BaseModel):
    theme: str
    language: str


@app.get("/start")
async def read_start(
    preferences: Annotated[Preferences | None, Cookie()] = None,
):
    if preferences is None:
        return {"theme": "light", "language": "en"}
    return preferences
```

If the request has neither cookie, `preferences` is `None`. If it has only one of them, FastAPI validates the model and the client gets a 422 for the missing one.

---

## 77. My FastAPI backend serves a shop site and an admin site on other domains. How do I let both call it from the browser?

[CORS (Cross-Origin Resource Sharing) > Use `CORSMiddleware`](https://fastapi.tiangolo.com/tutorial/cors/)

Add `CORSMiddleware` and list the origins of both sites in `allow_origins`. An origin is the scheme, the domain and the port, without a path.

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
    "https://shop.example.com",
    "https://admin.example.com",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization"],
)


@app.get("/products")
async def list_products():
    return [{"id": 1, "name": "Desk lamp"}]
```

The defaults are restrictive, so list every method and special header that the sites use. Add `allow_credentials=True` if they send cookies.

---

## 78. Can a FastAPI dependency declare its own query parameters, and does it have to return a dict?

[Dependencies > First Steps > Create a dependency, or "dependable"](https://fastapi.tiangolo.com/tutorial/dependencies/)

It can take all the parameters that a path operation function can take, and it can return anything you want. It is a normal function without a route decorator.

```python
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()

def date_range(start: date, end: date | None = None) -> tuple[date, date]:
    return start, end or date.today()

@app.get("/sales")
def read_sales(period: Annotated[tuple[date, date], Depends(date_range)]):
    first, last = period
    return {"from": first, "to": last}
```

`/sales?start=2026-03-01&end=2026-03-31` fills both parameters, and the route gets a tuple. `start` has no default, so a request without it gets a 422 error before your route runs.

---

## 79. How do I give a books route and an authors route in FastAPI the same search and paging parameters without copying them?

[Dependencies > First Steps > Import `Depends`](https://fastapi.tiangolo.com/tutorial/dependencies/)

Put the parameters into one function and add it to both routes with `Depends()`. FastAPI fills them from the query string, calls the function and passes the result to the route.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()
BOOKS = ["Dune", "Emma", "Ulysses"]
AUTHORS = ["Austen", "Herbert", "Joyce"]

def list_options(q: str = "", skip: int = 0, limit: int = 100) -> dict:
    return {"q": q, "skip": skip, "limit": limit}

def select(names: list[str], options: dict) -> list[str]:
    found = [name for name in names if options["q"].lower() in name.lower()]
    return found[options["skip"]:][:options["limit"]]

@app.get("/books")
def list_books(options: Annotated[dict, Depends(list_options)]):
    return select(BOOKS, options)

@app.get("/authors")
def list_authors(options: Annotated[dict, Depends(list_options)]):
    return select(AUTHORS, options)
```

Both routes now accept `q`, `skip` and `limit`. If you change a default in `list_options`, it changes for both.

---

## 80. Do I call my pagination function myself when I attach it to a FastAPI route, or only pass its name?

[Dependencies > First Steps > Declare the dependency, in the "dependant"](https://fastapi.tiangolo.com/tutorial/dependencies/)

Only pass the function, without parentheses. `Depends()` takes a single callable, and FastAPI calls it for every request.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, Query

app = FastAPI()

def pagination(
    page: Annotated[int, Query(ge=1)] = 1,
    size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> dict:
    return {"offset": (page - 1) * size, "limit": size}

@app.get("/tickets")
def list_tickets(paging: Annotated[dict, Depends(pagination)]):
    return {"tickets": [], "paging": paging}
```

FastAPI takes `page` and `size` from the query string, just as for a route function. With `Depends(pagination())` your code would call the function once while the file is loaded, and FastAPI would get a dict that it cannot call, so the app would not start.

---

## 81. Many of my FastAPI routes repeat the same long dependency annotation in their parameters. Can I give it a short name?

[Dependencies > Share `Annotated` dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/)

Yes. Store the whole `Annotated` value in a variable and use that variable as the parameter type. This is a type alias, which is plain Python and not a special FastAPI feature.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()

def date_filter(year: int = 2026, month: int | None = None) -> dict:
    return {"year": year, "month": month}

DateFilter = Annotated[dict, Depends(date_filter)]

@app.get("/invoices")
def list_invoices(period: DateFilter):
    return {"invoices": [], "period": period}

@app.get("/payments")
def list_payments(period: DateFilter):
    return {"payments": [], "period": period}
```

FastAPI sees the same annotation as before, so both routes still read `year` and `month` from the query string. Your editor keeps the type information too.

---

## 82. Is there a downside when my FastAPI paging dependency returns a plain dict?

[Classes as Dependencies > A `dict` from the previous example](https://fastapi.tiangolo.com/tutorial/dependencies/classes-as-dependencies/)

It works, but your editor cannot help you. It does not know which keys a `dict` has or which types the values are, so you get no completion. Return an object with typed attributes instead.

```python
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()


@dataclass
class Paging:
    skip: int
    limit: int


def get_paging(skip: int = 0, limit: int = 100) -> Paging:
    return Paging(skip=skip, limit=limit)


@app.get("/invoices")
async def list_invoices(paging: Annotated[Paging, Depends(get_paging)]):
    invoices = [f"INV-{number}" for number in range(1, 501)]
    return invoices[paging.skip : paging.skip + paging.limit]
```

Nothing changes for clients: `skip` and `limit` are still query parameters. In the route, the editor now completes `paging.limit` and knows that it is an `int`.

---

## 83. When a FastAPI dependency is a class, does my route receive the class itself or an object made from it?

[Classes as Dependencies > Use it](https://fastapi.tiangolo.com/tutorial/dependencies/classes-as-dependencies/)

It receives an object. FastAPI calls the class that you give to `Depends()`, which creates an instance, and passes this instance to your route.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()

books = ["Dune", "Emma", "Ulysses", "Dubliners"]


class BookFilter:
    def __init__(self, starts_with: str = "", limit: int = 10):
        self.starts_with = starts_with
        self.limit = limit


@app.get("/books")
async def list_books(book_filter: Annotated[BookFilter, Depends(BookFilter)]):
    found = [title for title in books if title.startswith(book_filter.starts_with)]
    return found[: book_filter.limit]
```

FastAPI reads the parameters of `__init__` like those of a route. Here `starts_with` and `limit` are query parameters, as in `/books?starts_with=Du&limit=1`.

---

## 84. In `Annotated[Filters, Depends(Filters)]`, which of the two `Filters` does FastAPI use to build the object?

[Classes as Dependencies > Type annotation vs `Depends`](https://fastapi.tiangolo.com/tutorial/dependencies/classes-as-dependencies/)

The one inside `Depends()`. FastAPI calls it to create the object. The first one is the type for your editor, so the two routes below receive the same thing.

```python
from typing import Annotated, Any

from fastapi import Depends, FastAPI

app = FastAPI()


class Filters:
    def __init__(self, city: str = "Utrecht", limit: int = 10):
        self.city = city
        self.limit = limit


@app.get("/hotels")
async def list_hotels(filters: Annotated[Filters, Depends(Filters)]):
    return {"city": filters.city, "limit": filters.limit}


@app.get("/hostels")
async def list_hostels(filters: Annotated[Any, Depends(Filters)]):
    return {"city": filters.city, "limit": filters.limit}
```

Declare the real type anyway, as in the first route. With `Any` you lose code completion and type checks for `filters`.

---

## 85. Do I have to write the class name twice when a FastAPI dependency is a class?

[Classes as Dependencies > Shortcut](https://fastapi.tiangolo.com/tutorial/dependencies/classes-as-dependencies/)

No. Leave the parentheses of `Depends()` empty, and FastAPI takes the class from the type of the parameter.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()

tickets = [{"id": 1, "open": True}, {"id": 2, "open": False}, {"id": 3, "open": True}]


class TicketFilter:
    def __init__(self, only_open: bool = False, limit: int = 20):
        self.only_open = only_open
        self.limit = limit


@app.get("/tickets")
async def list_tickets(ticket_filter: Annotated[TicketFilter, Depends()]):
    found = [t for t in tickets if t["open"] or not ticket_filter.only_open]
    return found[: ticket_filter.limit]
```

This is only a shortcut for `Annotated[TicketFilter, Depends(TicketFilter)]`. It fits when the dependency is the class itself. If a function creates the object, you still have to name that function in `Depends()`.

---

## 86. I already have a reusable `Annotated` type for my FastAPI key check. Can I use it on a route that ignores the checked value?

[Dependencies in path operation decorators > Add `dependencies` to the *path operation decorator*](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-in-path-operation-decorators/)

Yes. Put the type itself into the `dependencies` list of the route decorator. You do not have to wrap it in `Depends()` again.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

app = FastAPI()


async def verify_key(x_key: Annotated[str, Header()]) -> str:
    if x_key != "station-key":
        raise HTTPException(status_code=400, detail="X-Key header invalid")
    return x_key


VerifiedKey = Annotated[str, Depends(verify_key)]


@app.get("/key")
async def show_key(key: VerifiedKey):
    return {"key": key}


@app.get("/readings/", dependencies=[VerifiedKey])
async def list_readings():
    return [{"celsius": 21.5}, {"celsius": 22.0}]
```

Both routes run the same check, but `list_readings` does not receive the value. The alias works everywhere FastAPI accepts `dependencies=`. If an older FastAPI version rejects it, write `Depends(verify_key)` in the list.

---

## 87. Can a check that I only attach to a FastAPI route, without using its result, read headers and run another check first?

[Dependencies in path operation decorators > Dependencies errors and return values > Dependency requirements](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-in-path-operation-decorators/)

Yes. A dependency in the `dependencies` list of the decorator can declare headers and sub-dependencies like any other dependency.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

app = FastAPI()

STATION_KEYS = {"roof": "key-1", "garden": "key-2"}


async def get_station(x_station: Annotated[str, Header()]) -> str:
    if x_station not in STATION_KEYS:
        raise HTTPException(status_code=404, detail="Unknown station")
    return x_station


async def verify_station_key(
    station: Annotated[str, Depends(get_station)],
    x_key: Annotated[str, Header()],
) -> None:
    if x_key != STATION_KEYS[station]:
        raise HTTPException(status_code=403, detail="Wrong key")


@app.post("/readings/", dependencies=[Depends(verify_station_key)])
async def add_reading(celsius: float):
    return {"celsius": celsius}
```

You list only `verify_station_key`; FastAPI runs `get_station` before it. Both headers are required, so a request without one of them gets a 422 response.

---

## 88. How can I stop a FastAPI request with a 403 before my function runs, without adding an unused parameter to it?

[Dependencies in path operation decorators > Dependencies errors and return values > Raise exceptions](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-in-path-operation-decorators/)

Raise `HTTPException` in a dependency and list that dependency in the `dependencies` argument of the route decorator. The exception works there exactly as in a normal dependency.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

app = FastAPI()

STAFF_TOKEN = "change-me"


async def require_staff(x_staff_token: Annotated[str, Header()]) -> None:
    if x_staff_token != STAFF_TOKEN:
        raise HTTPException(status_code=403, detail="Staff only")


@app.delete("/books/{book_id}", dependencies=[Depends(require_staff)])
async def delete_book(book_id: int):
    return {"deleted": book_id}
```

With a wrong token the client gets the 403 and `delete_book` never runs. You can list several dependencies, and each of them can stop the request. Load a real token from your settings, not from the code.

---

## 89. My FastAPI dependency returns the current member. Does it still run on a route that needs only the check and not the member?

[Dependencies in path operation decorators > Dependencies errors and return values > Return values](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-in-path-operation-decorators/)

Yes, if you list it in the `dependencies` argument of the route decorator. FastAPI executes it like any other dependency and does not use the returned value.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

app = FastAPI()

MEMBERS = {"card-17": "Rosa", "card-23": "Ali"}


async def get_member(x_card: Annotated[str, Header()]) -> str:
    if x_card not in MEMBERS:
        raise HTTPException(status_code=401, detail="Unknown card")
    return MEMBERS[x_card]


@app.get("/profile")
async def read_profile(member: Annotated[str, Depends(get_member)]):
    return {"name": member}


@app.get("/new-books", dependencies=[Depends(get_member)])
async def list_new_books():
    return ["Dune", "Emma"]
```

So you can reuse the same function in both places and need no second version without a return value. If the card is unknown, both routes answer with 401.

---

## 90. Can the cleanup of one FastAPI dependency still use the object from another dependency that it builds on?

[Dependencies with yield > Sub-dependencies with `yield`](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/)

Yes. FastAPI runs the exit code of dependencies with `yield` in the correct order: first the dependent one, then the one that it needs. So the inner object is still available.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()


class Connection:
    def save(self, text: str):
        print("saved:", text)

    def close(self):
        print("connection closed")


async def get_connection():
    connection = Connection()
    try:
        yield connection
    finally:
        connection.close()


async def get_audit(connection: Annotated[Connection, Depends(get_connection)]):
    actions: list[str] = []
    try:
        yield actions
    finally:
        connection.save(", ".join(actions))


@app.post("/loans/{book_id}")
async def lend_book(book_id: int, audit: Annotated[list[str], Depends(get_audit)]):
    audit.append(f"lent book {book_id}")
    return {"book_id": book_id}
```

Here the actions are saved first, and the connection is closed after that. This works for any number of levels.

---

## 91. My FastAPI route answers 500, but the server log does not show my own exception. Can a dependency with cleanup code cause that?

[Dependencies with yield > Dependencies with `yield` and `except`](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/)

Yes, if it catches the exception with `except` around its `yield` and does not raise it again. FastAPI then does not see your exception, so the log does not say what went wrong. End the `except` block with `raise`.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()


class StockError(Exception):
    pass


def get_warehouse():
    try:
        yield "north"
    except StockError:
        print("undo the reservation")
        raise


@app.get("/stock/{article_id}")
def read_stock(article_id: int, warehouse: Annotated[str, Depends(get_warehouse)]):
    if article_id == 0:
        raise StockError(f"No shelf in warehouse {warehouse}")
    return {"article_id": article_id, "warehouse": warehouse}
```

The client still gets a 500, but the log now contains the traceback of `StockError`. If the client should see another status, raise an `HTTPException` in the `except` block instead.

---

## 92. Can a FastAPI dependency open a resource once at startup and share it with every request, instead of once per request?

[Dependencies with yield > Context Managers > Use a decorated function as a dependency](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/)

Yes. Pass `scope="lifespan"` to `Depends()`. FastAPI then enters the dependency at startup, gives all requests the same value and runs the cleanup at shutdown.

```python
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()


@asynccontextmanager
async def open_index():
    index = {"fastapi": [3, 8], "python": [1]}  # slow to load in real life
    try:
        yield index
    finally:
        index.clear()


SearchIndex = Annotated[
    dict[str, list[int]], Depends(open_index, scope="lifespan")
]


@app.get("/search")
async def search(word: str, index: SearchIndex):
    return {"word": word, "pages": index.get(word.lower(), [])}
```

You pass the function itself to `Depends()`, also when it is decorated with `@asynccontextmanager`. Without the `scope` argument every request would load a fresh index.

---

## 93. My connection class already works in a `with` block. How do I use it in a FastAPI dependency?

[Dependencies with yield > Context Managers > Using context managers in dependencies with `yield`](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/)

Use the `with` block inside the dependency function and `yield` the object from it. FastAPI continues after the `yield` when the request is done, and then the block ends.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()


class Connection:
    def find(self, isbn: str) -> dict:
        return {"isbn": isbn, "available": True}

    def close(self):
        print("connection closed")


class ConnectionManager:
    def __enter__(self):
        self.connection = Connection()
        return self.connection

    def __exit__(self, exc_type, exc_value, traceback):
        self.connection.close()


async def get_connection():
    with ConnectionManager() as connection:
        yield connection


@app.get("/books/{isbn}")
async def read_book(
    isbn: str, connection: Annotated[Connection, Depends(get_connection)]
):
    return connection.find(isbn)
```

`__exit__()` closes the connection, also when the route raises an error. For a class with `__aenter__()` and `__aexit__()` write `async with`.

---

## 94. How do I make sure that a colleague cannot forget the API key check when adding a new FastAPI endpoint?

[Global Dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/global-dependencies/)

Add the check to the whole application with `FastAPI(dependencies=[...])`. It then runs for every path operation, also for those that are added later.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

API_KEY = "change-me"


async def verify_key(x_key: Annotated[str, Header()]) -> None:
    if x_key != API_KEY:
        raise HTTPException(status_code=400, detail="X-Key header invalid")


app = FastAPI(dependencies=[Depends(verify_key)])


@app.get("/sensors/")
async def list_sensors():
    return [{"id": 1, "place": "roof"}]


@app.get("/alarms/")
async def list_alarms():
    return [{"sensor": 1, "level": "high"}]
```

Neither endpoint mentions the check, but both answer with an error if the `X-Key` header is wrong or missing. The list can hold several dependencies. Read the real key from your settings.

---

## 95. How do I move an optional search parameter into its own small function that other FastAPI dependencies can build on?

[Sub-dependencies > First dependency "dependable"](https://fastapi.tiangolo.com/tutorial/dependencies/sub-dependencies/)

Write a function that declares the query parameter with the default `None` and returns it. That is already a complete dependency, and other dependencies can use it with `Depends()`.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()
RECIPES = ["Tomato soup", "Pea soup", "Lemon cake"]

def search_term(q: str | None = None) -> str | None:
    return q

def clean_term(q: Annotated[str | None, Depends(search_term)]) -> str:
    return (q or "").strip().lower()

@app.get("/recipes")
def list_recipes(term: Annotated[str, Depends(clean_term)]):
    return [name for name in RECIPES if term in name.lower()]
```

`/recipes?q=Soup` returns both soups and `/recipes` returns everything. The parameter `q` is declared only in `search_term`, so you change its name or validation in one place.

---

## 96. How do I fall back to the last search term saved in a cookie when a FastAPI request has no search term?

[Sub-dependencies > Second dependency, "dependable" and "dependant"](https://fastapi.tiangolo.com/tutorial/dependencies/sub-dependencies/)

Write a dependency that takes the query value from another dependency and the saved term from an optional `Cookie()` parameter. It returns the cookie only if the query value is missing or empty.

```python
from typing import Annotated

from fastapi import Cookie, Depends, FastAPI

app = FastAPI()

def search_term(q: str | None = None) -> str | None:
    return q

def term_or_last(
    q: Annotated[str | None, Depends(search_term)],
    last_term: Annotated[str | None, Cookie()] = None,
) -> str | None:
    if not q:
        return last_term
    return q

@app.get("/books")
def search_books(term: Annotated[str | None, Depends(term_or_last)]):
    return {"searched_for": term}
```

The browser sends the cookie `last_term` only if an earlier response has set it, for example with `response.set_cookie("last_term", term)`. Without a query value and without a cookie the term is `None`.

---

## 97. My FastAPI route uses a dependency that itself has another dependency. Do I have to list both in the route?

[Sub-dependencies > Use the dependency](https://fastapi.tiangolo.com/tutorial/dependencies/sub-dependencies/)

No. Declare only the one whose result you need. FastAPI sees that it has a dependency of its own, solves that one first and passes the result in.

```python
from typing import Annotated

from fastapi import Depends, FastAPI

app = FastAPI()
TAX_RATES = {"IT": 0.22, "DE": 0.19}

def get_country(country: str = "IT") -> str:
    return country.upper()

def get_tax_rate(country: Annotated[str, Depends(get_country)]) -> float:
    return TAX_RATES.get(country, 0.0)

@app.get("/price")
def read_price(net: float, tax_rate: Annotated[float, Depends(get_tax_rate)]):
    return {"net": net, "gross": round(net * (1 + tax_rate), 2)}
```

For `/price?net=100&country=de` FastAPI runs `get_country`, then `get_tax_rate`, then the route. The query parameter `country` works although the route does not mention it.

---

## 98. In FastAPI, how do I turn a signup body into a stored record that has a hash instead of the password?

[Extra Models > Multiple models](https://fastapi.tiangolo.com/tutorial/extra-models/)

Use separate models for input, storage and output. Unpack `model_dump()` of the input into the storage model and pass the hash as an extra argument.

```python
import hashlib
import secrets

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class MemberIn(BaseModel):
    name: str
    password: str

class MemberOut(BaseModel):
    name: str

class MemberInDB(BaseModel):
    name: str
    hashed_password: str

members: list[MemberInDB] = []

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}:{digest.hex()}"

@app.post("/members", response_model=MemberOut)
def create_member(member_in: MemberIn):
    hashed = hash_password(member_in.password)
    member = MemberInDB(**member_in.model_dump(), hashed_password=hashed)
    members.append(member)
    return member
```

`MemberInDB` has no `password` field, so it ignores that key. `response_model=MemberOut` keeps the hash out of the response.

---

## 99. My request, response and database models in FastAPI share most fields. How do I avoid writing those fields three times?

[Extra Models > Reduce duplication](https://fastapi.tiangolo.com/tutorial/extra-models/)

Put the shared fields into a base model and let the other models inherit from it. Each of them then declares only what is different.

```python
import hashlib

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class DeviceBase(BaseModel):
    name: str
    location: str | None = None

class DeviceIn(DeviceBase):
    api_key: str

class DeviceOut(DeviceBase):
    pass

class DeviceInDB(DeviceBase):
    api_key_hash: str

devices: list[DeviceInDB] = []

@app.post("/devices", response_model=DeviceOut)
def create_device(device: DeviceIn):
    key_hash = hashlib.sha256(device.api_key.encode()).hexdigest()
    stored = DeviceInDB(**device.model_dump(), api_key_hash=key_hash)
    devices.append(stored)
    return stored
```

A field that you add to `DeviceBase` appears in all three models, with its validation and documentation. Keep secrets out of the base model, because `DeviceOut` would inherit them.

---

## 100. My FastAPI route returns either a truck or a van. Does the order of the two models in the union matter?

[Extra Models > `Union` or `anyOf`](https://fastapi.tiangolo.com/tutorial/extra-models/)

Usually not, because Pydantic looks for the model that fits best. FastAPI still recommends the more specific model first: `Truck | Van`, because `Truck` has an extra field.

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

class Vehicle(BaseModel):
    plate: str
    type: str

class Van(Vehicle):
    type: str = "van"

class Truck(Vehicle):
    type: str = "truck"
    axles: int

VEHICLES = {
    "v1": {"plate": "AB123", "type": "van"},
    "v2": {"plate": "CD456", "type": "truck", "axles": 3},
}

@app.get("/vehicles/{vehicle_id}", response_model=Truck | Van)
def read_vehicle(vehicle_id: str):
    if vehicle_id not in VEHICLES:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    return VEHICLES[vehicle_id]
```

A van has no `axles`, so it cannot match `Truck`, but a truck would also fit the less specific `Van`. OpenAPI describes the response with `anyOf`, in the order of the union.

---

## 101. How do I describe a FastAPI response whose keys are sensor names that I only know at runtime?

[Extra Models > Response with arbitrary `dict`](https://fastapi.tiangolo.com/tutorial/extra-models/)

Declare the response as a `dict` with the types of its keys and values, here `dict[str, float]`. A Pydantic model does not fit, because it needs the field names in advance.

```python
from fastapi import FastAPI

app = FastAPI()
temperatures: dict[str, float] = {"cellar": 12.5}

@app.put("/temperatures/{sensor}")
def save_temperature(sensor: str, value: float):
    temperatures[sensor] = value
    return {"sensor": sensor, "value": value}

@app.get("/temperatures", response_model=dict[str, float])
def read_temperatures():
    return temperatures
```

The docs show an object with number values and any keys. FastAPI still checks the values: if your code returns something that is not a number, the request ends with a server error instead of wrong data.

---

## 102. How can my FastAPI route send a machine-readable error code in a response header when it answers with 404?

[Handling Errors > Add custom headers](https://fastapi.tiangolo.com/tutorial/handling-errors/)

Raise `HTTPException` and pass a dict to its `headers` argument. FastAPI adds these headers to the error response.

```python
from fastapi import FastAPI, HTTPException

app = FastAPI()

parcels = {"P-100": "in transit"}


@app.get("/parcels/{parcel_id}")
async def read_parcel(parcel_id: str):
    if parcel_id not in parcels:
        raise HTTPException(
            status_code=404,
            detail="Parcel not found",
            headers={"X-Error-Code": "PARCEL_UNKNOWN"},
        )
    return {"parcel_id": parcel_id, "state": parcels[parcel_id]}
```

The client still gets the usual JSON body with `detail`, and the header comes on top of it. Names and values in `headers` must be strings.

---

## 103. A library raises its own exception inside several of my FastAPI routes. How do I turn it into a clean 409 response?

[Handling Errors > Install custom exception handlers](https://fastapi.tiangolo.com/tutorial/handling-errors/)

Register a handler for that exception class with `@app.exception_handler()`. It works for the whole app, so the routes do not need `try` blocks.

```python
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()


class SeatTakenError(Exception):
    def __init__(self, seat: str):
        self.seat = seat


@app.exception_handler(SeatTakenError)
async def seat_taken_handler(request: Request, exc: SeatTakenError):
    return JSONResponse(
        status_code=409,
        content={"message": f"Seat {exc.seat} is already taken"},
    )


@app.post("/seats/{seat}")
async def reserve_seat(seat: str):
    if seat == "A1":
        raise SeatTakenError(seat)
    return {"seat": seat, "reserved": True}
```

`SeatTakenError` stands for the class from your library, which you would import. The handler receives the request and the exception, and it must return a response object.

---

## 104. In my own FastAPI handler for invalid requests, how do I find out which field was wrong and why?

[Handling Errors > Override the default exception handlers > Override request validation exceptions](https://fastapi.tiangolo.com/tutorial/handling-errors/)

Register the handler for `RequestValidationError` and loop over `exc.errors()`. In each error, `loc` says where the problem is and `msg` says what is wrong.

```python
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

app = FastAPI()


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    problems = [
        {"field": list(error["loc"]), "reason": error["msg"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"problems": problems})


@app.get("/sensors/{sensor_id}")
async def read_sensor(sensor_id: int, days: int = 7):
    return {"sensor_id": sensor_id, "days": days}
```

For `/sensors/abc`, `loc` is `("path", "sensor_id")`. Its first part tells you whether the value came from the path, the query, a header or the body.

---

## 105. Our old client cannot parse JSON errors. How do I make every HTTP error from FastAPI plain text?

[Handling Errors > Override the default exception handlers > Override the `HTTPException` error handler](https://fastapi.tiangolo.com/tutorial/handling-errors/)

Override the handler for Starlette's `HTTPException` and return a `PlainTextResponse`. Invalid requests raise `RequestValidationError`, so that needs a handler too.

```python
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

app = FastAPI()


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    return PlainTextResponse(
        str(exc.detail), status_code=exc.status_code, headers=exc.headers
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    lines = [f"{error['loc']}: {error['msg']}" for error in exc.errors()]
    return PlainTextResponse("\n".join(lines), status_code=422)


@app.get("/meters/{meter_id}")
async def read_meter(meter_id: int):
    return {"meter_id": meter_id}
```

Starlette's class also covers FastAPI's own `HTTPException` and the 404 for an unknown URL.

---

## 106. Several FastAPI routes read the same tracing headers. How can I bundle them instead of listing each header every time?

[Header Parameter Models > Header Parameters with a Pydantic Model](https://fastapi.tiangolo.com/tutorial/header-param-models/)

Put the headers in a Pydantic model and declare the parameter with `Header()`. FastAPI fills each field from the request headers and gives you the model.

```python
from typing import Annotated

from fastapi import FastAPI, Header
from pydantic import BaseModel

app = FastAPI()


class TraceHeaders(BaseModel):
    traceparent: str | None = None
    x_source: str = "unknown"
    x_tag: list[str] = []


Trace = Annotated[TraceHeaders, Header()]


@app.get("/shipments")
async def list_shipments(trace: Trace):
    return {"shipments": [], "source": trace.x_source}


@app.get("/trucks")
async def list_trucks(trace: Trace):
    return {"trucks": [], "tags": trace.x_tag}
```

Underscores in the field names stand for hyphens, so `x_source` is read from the header `x-source`. A list field such as `x_tag` collects all values of a repeated header.

---

## 107. How can a FastAPI route reject requests that carry headers I did not declare?

[Header Parameter Models > Forbid Extra Headers](https://fastapi.tiangolo.com/tutorial/header-param-models/)

Read the headers with a Pydantic model and set `"extra": "forbid"` in its `model_config`. An unknown header then gets a 422 response with the error type `extra_forbidden`.

```python
from typing import Annotated

from fastapi import FastAPI, Header
from pydantic import BaseModel

app = FastAPI()


class DeviceHeaders(BaseModel):
    model_config = {"extra": "forbid"}

    x_device_id: str
    host: str | None = None
    user_agent: str | None = None
    accept: str | None = None
    accept_encoding: str | None = None
    connection: str | None = None


@app.get("/firmware")
async def read_firmware(headers: Annotated[DeviceHeaders, Header()]):
    return {"device": headers.x_device_id, "version": "1.4.2"}
```

The rule also applies to standard headers that clients send by themselves, such as `Host` and `User-Agent`, so declare each one that you allow. Browsers and proxies add more, so this suits only clients that you control.

---

## 108. How do I make FastAPI accept two headers together or neither, but reject a request with only one of them?

[Header Parameter Models > Optional Header Parameter Models](https://fastapi.tiangolo.com/tutorial/header-param-models/)

Make both headers required fields of a Pydantic model, and declare the parameter as this model `| None` with `Header()` and the default `None`.

```python
from typing import Annotated

from fastapi import FastAPI, Header
from pydantic import BaseModel

app = FastAPI()


class SignatureHeaders(BaseModel):
    x_signature: str
    x_signed_at: str


@app.post("/events")
async def receive_event(
    signature: Annotated[SignatureHeaders | None, Header()] = None,
):
    if signature is None:
        return {"signed": False}
    return {"signed": True, "signed_at": signature.x_signed_at}
```

If neither `x-signature` nor `x-signed-at` is sent, `signature` is `None`. As soon as one of them is there, FastAPI validates the model and answers 422 because the other one is missing.

---

## 109. Why does FastAPI look for my `user_agent` parameter in the query string instead of in the request headers?

[Header Parameters > Declare `Header` parameters](https://fastapi.tiangolo.com/tutorial/header-params/)

A simple parameter without further information is a query parameter. Declare it with `Header()` to read it from the headers.

```python
from typing import Annotated

from fastapi import FastAPI, Header

app = FastAPI()

@app.get("/download")
def choose_download(user_agent: Annotated[str | None, Header()] = None):
    is_windows = user_agent is not None and "Windows" in user_agent
    return {"file": "setup.exe" if is_windows else "setup.tar.gz"}
```

FastAPI replaces the underscore with a hyphen, so `user_agent` reads the `User-Agent` header. Defaults and extra validation work as with `Query()`, `Path()` and `Cookie()`. Here the value is `None` if the client does not send the header.

---

## 110. What type should a FastAPI header parameter have if a gateway may add that header zero, one or several times?

[Header Parameters > Duplicate headers](https://fastapi.tiangolo.com/tutorial/header-params/)

Use a list that can also be `None`, together with `Header()`. FastAPI then gives you all values of the repeated header as a Python `list`.

```python
from typing import Annotated

from fastapi import FastAPI, Header

app = FastAPI()

@app.get("/route-info")
def read_route_info(
    x_scan_node: Annotated[list[str] | None, Header()] = None,
):
    nodes = x_scan_node or []
    return {"count": len(nodes), "nodes": nodes}
```

Two headers `X-Scan-Node: a` and `X-Scan-Node: b` give a list with both values, and a single header gives a list with one value. Without the header the parameter is `None`. If you declare a plain `str`, you see only one of the values.

---

## 111. Can I use headings and bullet lists in the introduction at the top of my FastAPI docs page?

[Metadata and Docs URLs > Metadata for API](https://fastapi.tiangolo.com/tutorial/metadata/)

Yes. Write Markdown in the `description` argument of `FastAPI()`. The docs page renders it below the title.

```python
from fastapi import FastAPI

description = """
The library API lends books to members.

## Books

You can **search** the catalogue.

## Loans

* **Borrow** a book for four weeks.
* **Extend** a loan once.
"""

app = FastAPI(
    title="Library API",
    summary="Search books and manage loans.",
    description=description,
    version="1.2.0",
    contact={"name": "Library desk", "email": "desk@library.example.com"},
)


@app.get("/books/")
async def list_books():
    return [{"title": "Dune"}]
```

Start the lines of the text at the left edge as shown, because Markdown reads deeply indented lines as code. `summary` is a separate short text.

---

## 112. How do I state the MIT license in my FastAPI docs without linking to a license text?

[Metadata and Docs URLs > License identifier](https://fastapi.tiangolo.com/tutorial/metadata/)

Pass `license_info` to `FastAPI()` with an `identifier` instead of a `url`. The identifier is the short standard name of the license.

```python
from fastapi import FastAPI

app = FastAPI(
    title="Weather station",
    version="1.0.0",
    license_info={
        "name": "MIT License",
        "identifier": "MIT",
    },
)


@app.get("/readings/")
async def list_readings():
    return [{"celsius": 21.5}]
```

Keep the `name`, it is required. Use either `identifier` or `url`, not both. This needs FastAPI 0.99.0 or newer, because `identifier` came with OpenAPI 3.1.0.

---

## 113. My FastAPI app serves two documentation pages. How do I move Swagger UI to another path and drop the other page?

[Metadata and Docs URLs > Docs URLs](https://fastapi.tiangolo.com/tutorial/metadata/)

Set `docs_url` to the new path and `redoc_url=None` when you create the app. The first one belongs to Swagger UI, the second one to ReDoc.

```python
from fastapi import FastAPI

app = FastAPI(docs_url="/help", redoc_url=None)


@app.get("/bookings/")
async def list_bookings():
    return [{"room": 101, "guest": "Rosa"}]
```

Swagger UI is now at `/help`, and `/docs` and `/redoc` return 404. With `docs_url=None` you can switch off Swagger UI in the same way. The schema at `/openapi.json` stays available.

---

## 114. How can I add an API version header to every FastAPI response without changing each route?

[Middleware > Create a middleware](https://fastapi.tiangolo.com/tutorial/middleware/)

Write a middleware with `@app.middleware("http")`. It receives the request and the function `call_next`, which passes the request to the route and gives you the response to modify.

```python
from fastapi import FastAPI, Request

app = FastAPI()


@app.middleware("http")
async def add_version_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-API-Version"] = "2.3"
    return response


@app.get("/tickets")
async def list_tickets():
    return [{"id": 1, "title": "Printer is offline"}]
```

Do not forget `await` before `call_next(request)` and the `return response` at the end, or every request fails. The prefix `X-` is a common way to mark your own headers.

---

## 115. Which clock should I use to measure how long FastAPI needs for each request, and where do I read it?

[Middleware > Create a middleware > Before and after the `response`](https://fastapi.tiangolo.com/tutorial/middleware/)

Use `time.perf_counter()` in a middleware, and read it before and after `await call_next(request)`. It can be more precise for this than `time.time()`.

```python
import time

from fastapi import FastAPI, Request

app = FastAPI()


@app.middleware("http")
async def add_process_time(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    seconds = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{seconds:.6f}"
    return response


@app.get("/reports/{year}")
def read_report(year: int):
    return {"year": year, "total": sum(range(year))}
```

Code before `call_next` runs before any route receives the request. Code after it runs when the response has been generated but not yet returned to the client, so you can still add the time as a header.

---

## 116. My FastAPI docs page is one long list. How do I put the room and booking endpoints under separate headings?

[Path Operation Configuration > Tags](https://fastapi.tiangolo.com/tutorial/path-operation-configuration/)

Pass the `tags` parameter to each route decorator, with a list of strings. The docs page shows one group for every tag.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Booking(BaseModel):
    room: int
    guest: str


@app.get("/rooms/", tags=["rooms"])
async def list_rooms():
    return [{"number": 101}, {"number": 102}]


@app.get("/bookings/", tags=["bookings"])
async def list_bookings():
    return [{"room": 101, "guest": "Rosa"}]


@app.post("/bookings/", tags=["bookings"])
async def create_booking(booking: Booking) -> Booking:
    return booking
```

Usually one tag for each route is enough. The tags are part of the OpenAPI schema, so other tools that read the schema can use them too.

---

## 117. I want to rename a group on the FastAPI docs page without editing every route that belongs to it. How?

[Path Operation Configuration > Tags > Tags with Enums](https://fastapi.tiangolo.com/tutorial/path-operation-configuration/)

Store the tag names in an `Enum` and pass its members to `tags`. FastAPI accepts them the same way as plain strings.

```python
from enum import Enum

from fastapi import FastAPI

app = FastAPI()


class Tags(Enum):
    rooms = "Rooms"
    bookings = "Bookings"


@app.get("/rooms/", tags=[Tags.rooms])
async def list_rooms():
    return [{"number": 101}]


@app.get("/rooms/free", tags=[Tags.rooms])
async def list_free_rooms():
    return [{"number": 102}]


@app.get("/bookings/", tags=[Tags.bookings])
async def list_bookings():
    return [{"room": 101, "guest": "Rosa"}]
```

To rename the group, change only the value, for example `rooms = "Meeting rooms"`. The routes keep `Tags.rooms`. In a big application this also makes sure that related routes always use the same tag.

---

## 118. My FastAPI docstring describes the whole endpoint. Where do I put a sentence that describes only what comes back?

[Path Operation Configuration > Response description](https://fastapi.tiangolo.com/tutorial/path-operation-configuration/)

Use the `response_description` parameter of the route decorator. The docstring stays the description of the path operation in general.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Reading(BaseModel):
    sensor_id: int
    celsius: float


@app.post(
    "/readings/",
    summary="Store a reading",
    response_description="The stored reading",
)
async def create_reading(reading: Reading) -> Reading:
    """
    Store one temperature reading:

    - **sensor_id**: the number printed on the sensor
    - **celsius**: the measured temperature
    """
    return reading
```

OpenAPI requires a description for the response of every path operation. If you do not give one, FastAPI fills in the text "Successful Response".

---

## 119. If I mark a FastAPI endpoint as obsolete in the docs, can old clients still call it?

[Path Operation Configuration > Deprecate a *path operation*](https://fastapi.tiangolo.com/tutorial/path-operation-configuration/)

Yes. `deprecated=True` in the route decorator only marks the path operation in the docs. The endpoint is not removed and answers as before.

```python
from fastapi import FastAPI

app = FastAPI()

READINGS = [{"sensor": 1, "celsius": 21.5}]


@app.get("/readings/", tags=["readings"])
async def list_readings():
    return READINGS


@app.get("/measurements/", tags=["readings"], deprecated=True)
async def list_measurements():
    return READINGS
```

Swagger UI shows `/measurements/` clearly as deprecated next to the new `/readings/`. The response itself contains no warning, so tell your clients before you delete the old route.

---

## 120. Does the order of my FastAPI routes matter when two of them can match the same URL?

[Path Parameters > Order matters](https://fastapi.tiangolo.com/tutorial/path-params/)

Yes. FastAPI checks the routes in the order in which you declare them, and the first match wins. Declare the fixed path before the path with a parameter.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/reports/latest")
async def read_latest_report():
    return {"report": "the newest one"}


@app.get("/reports/{report_id}")
async def read_report(report_id: str):
    return {"report": report_id}
```

In the other order, a request to `/reports/latest` would call `read_report` with `report_id="latest"`. For the same reason you cannot redefine a route: if two functions have the same method and path, only the first one is ever used.

---

## 121. How do I make the FastAPI docs offer only the valid room types for a part of the URL path?

[Path Parameters > Predefined values > Create an `Enum` class](https://fastapi.tiangolo.com/tutorial/path-params/)

Create a subclass of `StrEnum` with the allowed values and use it as the type of the path parameter. The docs then know the possible values and that they are strings.

```python
from enum import StrEnum

from fastapi import FastAPI

app = FastAPI()


class RoomType(StrEnum):
    single = "single"
    double = "double"
    suite = "suite"


PRICES = {RoomType.single: 80, RoomType.double: 120, RoomType.suite: 300}


@app.get("/rooms/{room_type}/price")
async def read_price(room_type: RoomType):
    return {"room_type": room_type, "price": PRICES[room_type]}
```

Any other value, such as `/rooms/castle/price`, gets a 422 error that lists the allowed ones. In the route you can compare with the member (`room_type is RoomType.suite`) or with the string (`room_type == "suite"`).

---

## 122. What does the client receive when a FastAPI route returns an enum member inside a dictionary?

[Path Parameters > Predefined values > Working with Python *enumerations* > Return *enumeration members*](https://fastapi.tiangolo.com/tutorial/path-params/)

The client receives the value of the member, here a plain string. FastAPI converts enum members before it sends the response, also when they are nested in a dict or a list.

```python
from enum import StrEnum

from fastapi import FastAPI

app = FastAPI()


class Status(StrEnum):
    paid = "paid"
    shipped = "shipped"


@app.get("/orders/{order_id}")
async def read_order(order_id: int):
    return {
        "order_id": order_id,
        "status": Status.shipped,
        "history": [Status.paid, Status.shipped],
    }
```

The response for order 7 is `{"order_id": 7, "status": "shipped", "history": ["paid", "shipped"]}`. You do not have to write `.value` yourself.

---

## 123. How can a FastAPI path parameter receive an absolute file path together with its first slash?

[Path Parameters > Path parameters containing paths > Path convertor](https://fastapi.tiangolo.com/tutorial/path-params/)

Declare the parameter with the `:path` convertor, so that it matches slashes too. In the URL, write a double slash before the file path.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/logs/{log_path:path}")
async def read_log_path(log_path: str):
    return {"log_path": log_path, "is_absolute": log_path.startswith("/")}
```

`/logs//var/log/app.log` gives `log_path="/var/log/app.log"`, but `/logs/var/log/app.log` gives `"var/log/app.log"` without the first slash. If you open a file with this value, check first that it is in an allowed folder, because the client can send any path.

---

## 124. How do I cap the page size, limit the sort columns and accept repeated tags through a single FastAPI route parameter?

[Query Parameter Models > Query Parameters with a Pydantic Model](https://fastapi.tiangolo.com/tutorial/query-param-models/)

Put the query parameters into a Pydantic model and declare the route parameter with `Query()`. FastAPI fills each field from the query string and gives you the validated model.

```python
from typing import Annotated, Literal

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

app = FastAPI()

class PhotoQuery(BaseModel):
    limit: int = Field(50, gt=0, le=100)
    offset: int = Field(0, ge=0)
    order_by: Literal["taken_at", "uploaded_at"] = "taken_at"
    tags: list[str] = []

@app.get("/photos")
def list_photos(query: Annotated[PhotoQuery, Query()]):
    return {"photos": [], "limit": query.limit, "tags": query.tags}
```

`/photos?limit=20&order_by=uploaded_at&tags=sea&tags=sun` fills the whole model. A `limit` above 100 or another `order_by` gets a 422 error. Do not forget `Query()`: without it FastAPI expects the model as a JSON body.

---

## 125. How can my FastAPI route answer with an error when a client misspells a query parameter, instead of silently ignoring it?

[Query Parameter Models > Forbid Extra Query Parameters](https://fastapi.tiangolo.com/tutorial/query-param-models/)

Collect the query parameters in a Pydantic model that forbids extra fields, and declare the route parameter with `Query()`.

```python
from typing import Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

app = FastAPI()

class BookingFilter(BaseModel):
    model_config = {"extra": "forbid"}

    limit: int = Field(20, gt=0, le=100)
    city: str | None = None

@app.get("/bookings")
def list_bookings(booking_filter: Annotated[BookingFilter, Query()]):
    return {"bookings": [], "filter": booking_filter}
```

A request to `/bookings?limit=10&citty=Rome` now gets a 422 error which says that `citty` is not allowed. This also rejects harmless extras, such as tracking parameters in a link, so use it only where you really want to be strict.

---

## 126. Can one FastAPI route take its paging and its filter query parameters from two separate classes?

[Query Parameter Models > Combine Parameter Models](https://fastapi.tiangolo.com/tutorial/query-param-models/)

Yes. Declare one parameter for each Pydantic model and give both `Query()`. Single query parameters can stand next to them.

```python
from typing import Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

app = FastAPI()

class Paging(BaseModel):
    limit: int = Field(10, ge=1, le=100)
    offset: int = Field(0, ge=0)

class OrderFilter(BaseModel):
    status: list[str] = []

@app.get("/orders")
def list_orders(
    paging: Annotated[Paging, Query()],
    order_filter: Annotated[OrderFilter, Query()],
    search: str | None = None,
):
    return {"paging": paging, "filter": order_filter, "search": search}
```

All names stay on the same level: `/orders?limit=5&offset=10&status=open&status=paid&search=lamp`. There is no `paging` or `order_filter` key in the URL. Each model is validated on its own, with its own defaults and validators.

---

## 127. How do I accept an optional start and end date in FastAPI so that sending only one of them is an error?

[Query Parameter Models > Optional Query Parameter Models](https://fastapi.tiangolo.com/tutorial/query-param-models/)

Put both dates into one Pydantic model as required fields and make the whole group optional: add `| None` to the type and `None` as the default.

```python
from datetime import date
from typing import Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel

app = FastAPI()

class Period(BaseModel):
    start: date
    end: date

@app.get("/reservations")
def list_reservations(
    limit: int = 10,
    period: Annotated[Period | None, Query()] = None,
):
    if period is None:
        return {"limit": limit, "period": "all"}
    return {"limit": limit, "start": period.start, "end": period.end}
```

Without dates `period` is `None`. If a client sends only `start` or only `end`, the model is validated and the missing field causes a 422 error. The `= None` is important: with `| None` alone the parameter is still required.

---

## 128. Everything after the `?` in a URL is text. How does my FastAPI route get real numbers from it?

[Query Parameters](https://fastapi.tiangolo.com/tutorial/query-params/)

Declare the function parameters with the types `int` or `float`. Parameters that are not part of the path are query parameters, and FastAPI converts their text to the declared type.

```python
from fastapi import FastAPI

app = FastAPI()

flights = [
    {"to": "Rome", "price": 89.0, "seats": 4},
    {"to": "Oslo", "price": 140.0, "seats": 1},
]


@app.get("/flights")
async def list_flights(seats: int = 1, max_price: float = 500.0):
    return [
        flight
        for flight in flights
        if flight["seats"] >= seats and flight["price"] <= max_price
    ]
```

For `/flights?seats=2&max_price=99.5` the function gets the numbers `2` and `99.5`. The values are also validated: `seats=two` gives the client a 422 error, and your function does not run.

---

## 129. Does the order of the arguments in a FastAPI route function have to match their order in the URL?

[Query Parameters > Multiple path and query parameters](https://fastapi.tiangolo.com/tutorial/query-params/)

No. FastAPI recognizes them by name. A name that is also in the path is a path parameter, and the others are query parameters.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/libraries/{library_id}/books/{book_id}")
async def read_book(book_id: str, library_id: int, details: bool = False):
    book = {"book_id": book_id, "library_id": library_id}
    if details:
        book["description"] = "A long description of the book"
    return book
```

Here `book_id` comes first in the function although it is last in the URL, and `details` is read from `?details=true`. The names must be spelled exactly as in the path. Python itself only requires that parameters without a default come before those with one.

---

## 130. How do I make FastAPI refuse a request when the client leaves out the `city` query parameter?

[Query Parameters > Required query parameters](https://fastapi.tiangolo.com/tutorial/query-params/)

Declare `city` without a default value. A query parameter that has no default is required.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/forecast")
async def read_forecast(city: str, days: int = 3):
    return {"city": city, "days": days, "forecast": ["sunny"] * days}
```

`GET /forecast` now gets a 422 response with an error of type `missing` at `["query", "city"]` and the message "Field required". `GET /forecast?city=Lisbon` works, because `days` has a default. To make a parameter optional without a special value, set its default to `None`.

---

## 131. How can one FastAPI route have a mandatory filter, one with a fallback value and one that may be left out?

[Query Parameters > Required query parameters](https://fastapi.tiangolo.com/tutorial/query-params/)

The default value decides. No default makes a query parameter required, a normal value is the fallback, and `None` makes it optional.

```python
from fastapi import FastAPI

app = FastAPI()

rentals = [
    {"city": "Delft", "rooms": 2, "price": 1200.0},
    {"city": "Delft", "rooms": 3, "price": 1650.0},
]


@app.get("/rentals")
async def list_rentals(city: str, min_rooms: int = 1, max_price: float | None = None):
    found = [r for r in rentals if r["city"] == city and r["rooms"] >= min_rooms]
    if max_price is not None:
        found = [r for r in found if r["price"] <= max_price]
    return found
```

`/rentals?city=Delft` is enough for a valid request. Without `city` the client gets a 422 error. Check `max_price` for `None` before you compare it.

---

## 132. How do I get the original name of a picture that someone uploads to my FastAPI route?

[Request Files > Import `File`](https://fastapi.tiangolo.com/tutorial/request-files/)

Declare the parameter as `UploadFile` and read its `filename` attribute. A parameter of type `bytes` with `File()` gives you only the contents, not the name.

```python
from fastapi import FastAPI, UploadFile

app = FastAPI()


@app.post("/pictures/")
async def upload_picture(picture: UploadFile):
    return {"original_name": picture.filename}
```

Import `UploadFile` from `fastapi`; it needs no `File()` next to it. The name comes from the client, so do not use it unchecked as a path on your disk. FastAPI needs the package `python-multipart` for uploads.

---

## 133. I typed a FastAPI parameter as `bytes`, but the uploaded file never arrives in it. What is missing?

[Request Files > Define `File` Parameters](https://fastapi.tiangolo.com/tutorial/request-files/)

`File()` is missing. Without it FastAPI takes the parameter for a query parameter or a JSON body value, and not for a file in the form data.

```python
from typing import Annotated

from fastapi import FastAPI, File

app = FastAPI()


@app.post("/receipts/")
async def upload_receipt(receipt: Annotated[bytes, File()]):
    return {"size": len(receipt)}
```

FastAPI reads the file for you and `receipt` holds its contents. The whole file is stored in memory, which is fine for small files. For large files `UploadFile` is the better type.

---

## 134. My FastAPI route reads a small signature image as `bytes`. How do I let clients send the form without it?

[Request Files > Optional File Upload](https://fastapi.tiangolo.com/tutorial/request-files/)

Allow `None` in the type and set `None` as the default value. The route then runs without the file, and the parameter is `None`.

```python
from typing import Annotated

from fastapi import FastAPI, File, Form

app = FastAPI()


@app.post("/deliveries/")
async def confirm_delivery(
    receiver: Annotated[str, Form()],
    signature: Annotated[bytes | None, File()] = None,
):
    if not signature:
        return {"receiver": receiver, "signed": False}
    return {"receiver": receiver, "signed": True, "size": len(signature)}
```

The default is the important part: `bytes | None` without `= None` still makes the file required. For an `UploadFile` it works the same way: `signature: UploadFile | None = None`.

---

## 135. How do I show a short explanation for a multi-file upload field in the FastAPI docs?

[Request Files > Multiple File Uploads > Multiple File Uploads with Additional Metadata](https://fastapi.tiangolo.com/tutorial/request-files/)

Add `File(description=...)` to the annotation of the parameter. This also works for a list of `UploadFile`, which would need no `File()` otherwise.

```python
from typing import Annotated

from fastapi import FastAPI, File, UploadFile

app = FastAPI()


@app.post("/listings/photos")
async def upload_photos(
    photos: Annotated[
        list[UploadFile],
        File(description="Photos of the flat, the first one is the cover"),
    ],
):
    return {"filenames": [photo.filename for photo in photos]}
```

The text is in the OpenAPI schema and Swagger UI shows it at the `photos` field. With `list[bytes]` you write it the same way. The client sends every file under the same field name, `photos`.

---

## 136. Can one FastAPI route read an HTML form into two separate Pydantic models plus a single extra field?

[Form Models > Combine Form Models](https://fastapi.tiangolo.com/tutorial/request-form-models/)

Yes. Give each model its own parameter with `Form()` and declare the single field with `Form()` as well.

```python
from typing import Annotated

from fastapi import FastAPI, Form
from pydantic import BaseModel

app = FastAPI()


class Contact(BaseModel):
    name: str
    phone: str


class Address(BaseModel):
    street: str
    city: str


@app.post("/deliveries/")
async def create_delivery(
    contact: Annotated[Contact, Form()],
    address: Annotated[Address, Form()],
    coupon: Annotated[str, Form()] = "",
):
    return {"contact": contact, "address": address, "coupon": coupon}
```

The form stays flat: the client sends `name`, `phone`, `street`, `city` and `coupon` as normal fields. Do not set `extra="forbid"` in one of the models, because it would reject the fields that belong to the other parameters.

---

## 137. In FastAPI, how do I make a group of form fields optional as a whole but require all of them once one is sent?

[Form Models > Optional Form Models](https://fastapi.tiangolo.com/tutorial/request-form-models/)

Put the group into a Pydantic model and declare it as `Annotated[Company | None, Form()] = None`.

```python
from typing import Annotated

from fastapi import FastAPI, Form
from pydantic import BaseModel

app = FastAPI()


class Company(BaseModel):
    company_name: str
    vat_number: str


@app.post("/orders/")
async def create_order(
    email: Annotated[str, Form()],
    company: Annotated[Company | None, Form()] = None,
):
    if company is None:
        return {"email": email, "invoice_to": "private person"}
    return {"email": email, "invoice_to": company.company_name}
```

Without both fields `company` is `None`, and with only one of them the client gets a 422 error. The default `= None` is necessary, because `| None` alone keeps the group required. An empty submitted value also counts as sent, and browsers do submit empty text inputs.

---

## 138. Can the text fields of a FastAPI upload form go into one Pydantic model while the file stays a separate parameter?

[Form Models > Form Models and Files](https://fastapi.tiangolo.com/tutorial/request-form-models/)

Yes. Declare the model with `Form()` and add a normal `UploadFile` parameter next to it.

```python
from typing import Annotated

from fastapi import FastAPI, Form, UploadFile
from pydantic import BaseModel

app = FastAPI()


class Application(BaseModel):
    name: str
    position: str
    years: int = 0


@app.post("/applications/")
async def create_application(
    application: Annotated[Application, Form()], resume: UploadFile
):
    content = await resume.read()
    return {
        "application": application,
        "filename": resume.filename,
        "size": len(content),
    }
```

The client sends everything as `multipart/form-data`: `name`, `position` and `years` as form fields and `resume` as the file. The model is filled from the form fields and not from a JSON string.

---

## 139. In one FastAPI form I need the size of a small thumbnail, the media type of a video and a text token. How?

[Request Forms and Files > Import `File` and `Form`](https://fastapi.tiangolo.com/tutorial/request-forms-and-files/)

Declare three parameters: the thumbnail as `bytes` with `File()`, the video as `UploadFile` with `File()` and the token as `str` with `Form()`.

```python
from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile

app = FastAPI()


@app.post("/videos/")
async def upload_video(
    thumbnail: Annotated[bytes, File()],
    video: Annotated[UploadFile, File()],
    token: Annotated[str, Form()],
):
    return {
        "thumbnail_size": len(thumbnail),
        "video_type": video.content_type,
        "token": token,
    }
```

`bytes` gives you the contents directly, so `len()` is the size. `UploadFile` has the attribute `content_type`, which is what the client claims and not a check of the data. All three values arrive in one `multipart/form-data` request.

---

## 140. Why can my FastAPI upload endpoint not also receive a normal JSON body next to the file?

[Request Forms and Files > Define `File` and `Form` parameters](https://fastapi.tiangolo.com/tutorial/request-forms-and-files/)

A request body has only one encoding. With a file it is `multipart/form-data` and not `application/json`. This is part of the HTTP protocol and not a limit of FastAPI, so send the other values as form fields with `Form()`.

```python
from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile

app = FastAPI()


@app.post("/applications/")
async def send_application(
    cv: Annotated[UploadFile, File()],
    name: Annotated[str, Form()],
    years_of_experience: Annotated[int, Form()],
):
    return {
        "cv": cv.filename,
        "name": name,
        "years_of_experience": years_of_experience,
    }
```

You can declare as many `File` and `Form` parameters as you need, and FastAPI still converts and validates the form values. Do not add `Body` fields that you expect as JSON to the same route.

---

## 141. Why does my FastAPI form route answer 422 when a visitor leaves the newsletter checkbox empty?

[Form Data > Boolean Form Fields](https://fastapi.tiangolo.com/tutorial/request-forms/)

Browsers leave an unchecked checkbox out of the form, so your required field is missing. Give the boolean form parameter the default `False`.

```python
from typing import Annotated

from fastapi import FastAPI, Form

app = FastAPI()


@app.post("/signup/")
async def sign_up(
    email: Annotated[str, Form()],
    newsletter: Annotated[bool, Form()] = False,
):
    return {"email": email, "newsletter": newsletter}
```

Now an empty checkbox gives `False`. A checked one sends its value, which is `"on"` if the HTML sets no other, and FastAPI accepts `"on"` as `True`.

---

## 142. Can FastAPI learn the shape of a response from the type hints of my function, without an argument in the decorator?

[Response Model - Return Type](https://fastapi.tiangolo.com/tutorial/response-model/)

Yes. Annotate the return type of the route function. It can be a Pydantic model, a list, a dictionary or a simple value such as an integer.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Booking(BaseModel):
    guest: str
    nights: int = 1


bookings = [Booking(guest="Ada", nights=3), Booking(guest="Linus")]


@app.post("/bookings/")
async def create_booking(booking: Booking) -> Booking:
    bookings.append(booking)
    return booking


@app.get("/bookings/")
async def read_bookings() -> list[Booking]:
    return bookings


@app.get("/bookings/count")
async def count_bookings() -> int:
    return len(bookings)
```

FastAPI uses the annotation to validate the returned data and to document the response in OpenAPI. If the returned data does not fit the annotation, the client gets a 500 error.

---

## 143. My FastAPI route returns plain dicts, so the type checker rejects `list[Invoice]` as return type. How do I declare the model?

[Response Model - Return Type > `response_model` Parameter](https://fastapi.tiangolo.com/tutorial/response-model/)

Pass the model to the decorator as `response_model` and annotate the function with `Any`. FastAPI uses `response_model`, and the type checker has nothing to complain about.

```python
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Invoice(BaseModel):
    number: str
    total: float


@app.get("/invoices/", response_model=list[Invoice])
async def read_invoices() -> Any:
    return [
        {"number": "2024-01", "total": 42.0, "internal_note": "late payer"},
        {"number": "2024-02", "total": 32.5},
    ]
```

`response_model` is an argument of the decorator, not of the function. FastAPI still documents, validates and filters the data, so `internal_note` is not sent to the client.

---

## 144. How do I accept a PIN when a library member registers but keep it out of the FastAPI response?

[Response Model - Return Type > Add an output model](https://fastapi.tiangolo.com/tutorial/response-model/)

Use two models: an input model with the PIN and an output model without it. Set the output model as `response_model`.

```python
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class MemberIn(BaseModel):
    name: str
    pin: str
    phone: str | None = None


class MemberOut(BaseModel):
    name: str
    phone: str | None = None


@app.post("/members/", response_model=MemberOut)
async def create_member(member: MemberIn) -> Any:
    return member
```

The route returns the same object that contains the PIN, but the response has only the fields of `MemberOut`. The return annotation is `Any` because the function really returns a `MemberIn`, and a type checker would reject `MemberOut` there.

---

## 145. Do I have to remove private fields by hand before a FastAPI route returns an object that contains them?

[Response Model - Return Type > Add an output model](https://fastapi.tiangolo.com/tutorial/response-model/)

No. Declare a model without these fields as `response_model` and return the object as it is. FastAPI filters out all data that is not declared in the output model.

```python
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()


class Product(BaseModel):
    name: str
    price: float
    purchase_price: float


class PublicProduct(BaseModel):
    name: str
    price: float


stock = {1: Product(name="Lamp", price=40, purchase_price=12.5)}


@app.get("/products/{product_id}", response_model=PublicProduct)
async def read_product(product_id: int) -> Any:
    if product_id not in stock:
        raise HTTPException(status_code=404, detail="Product not found")
    return stock[product_id]
```

The client gets only `{"name": "Lamp", "price": 40.0}`. This is also safer than removing fields by hand: a private field that you add to `Product` later stays private.

---

## 146. How can the FastAPI docs show one complete, realistic sample booking instead of generated placeholder values?

[Declare Request Example Data > Extra JSON Schema data in Pydantic models](https://fastapi.tiangolo.com/tutorial/schema-extra-example/)

Add the sample to the model with `model_config`: put it into the `examples` list under `json_schema_extra`. It becomes part of the JSON Schema of the model, and the docs use it.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Booking(BaseModel):
    guest: str
    room: int
    nights: int = 1
    note: str | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "guest": "Ada Lovelace",
                    "room": 12,
                    "nights": 3,
                    "note": "Arrives late",
                }
            ]
        }
    }


@app.post("/bookings/")
async def create_booking(booking: Booking):
    return booking
```

The sample is copied into the schema as it is. Nothing checks it against the model, so update it when you rename a field.

---

## 147. How do I give every property of a FastAPI request model its own sample value in the docs?

[Declare Request Example Data > `Field` additional arguments](https://fastapi.tiangolo.com/tutorial/schema-extra-example/)

Set `examples` in the `Field()` of each property. The values go into the JSON Schema, and the docs show them.

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()


class Sensor(BaseModel):
    name: str = Field(examples=["greenhouse-1"])
    interval: int = Field(gt=0, examples=[60])
    unit: str | None = Field(default=None, examples=["celsius"])


@app.put("/sensors/{sensor_id}")
async def update_sensor(sensor_id: int, sensor: Sensor):
    return {"sensor_id": sensor_id, "sensor": sensor}
```

`examples` is always a list, even for one value. It is only documentation and not a default: `name` and `interval` stay required, and an optional property still needs `default=None`.

---

## 148. Is a Pydantic model a good type for the signed-in customer in FastAPI, although it never comes from a request body?

[Get Current User > Create a user model](https://fastapi.tiangolo.com/tutorial/security/get-current-user/)

Yes. You can use Pydantic models anywhere in your code, not only for bodies. Let a dependency create the model and pass it to the route.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

class Customer(BaseModel):
    username: str
    email: str | None = None
    disabled: bool | None = None

CUSTOMERS = {"token-1": Customer(username="lea", email="lea@example.com")}

def get_customer(token: Annotated[str, Depends(oauth2_scheme)]) -> Customer:
    if token not in CUSTOMERS:
        raise HTTPException(401, "Invalid token", {"WWW-Authenticate": "Bearer"})
    return CUSTOMERS[token]

@app.get("/me")
def read_me(customer: Annotated[Customer, Depends(get_customer)]) -> Customer:
    return customer
```

The route works with a `Customer` object, so your editor knows fields such as `customer.email`. The dictionary with tokens is only demo data.

---

## 149. How does my FastAPI dependency that looks up the current member get the token from the Authorization header?

[Get Current User > Create a `get_current_user` dependency](https://fastapi.tiangolo.com/tutorial/security/get-current-user/)

Give it a sub-dependency. Its `token` parameter depends on an `OAuth2PasswordBearer` object, which reads the bearer token from the header and returns it as a `str`.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import OAuth2PasswordBearer

app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
MEMBERS = {"demo-token": "mia"}  # replace with your real lookup

async def get_current_member(token: Annotated[str, Depends(oauth2_scheme)]) -> str:
    member = MEMBERS.get(token)
    if member is None:
        raise HTTPException(401, "Invalid token", {"WWW-Authenticate": "Bearer"})
    return member

@app.get("/loans")
async def list_loans(member: Annotated[str, Depends(get_current_member)]):
    return {"member": member, "loans": []}
```

The route only declares `get_current_member`; FastAPI gets the token first. If the header is missing, `oauth2_scheme` answers with 401 and your function does not run.

---

## 150. How can I build and try protected FastAPI routes before the real token decoding is ready?

[Get Current User > Get the user](https://fastapi.tiangolo.com/tutorial/security/get-current-user/)

Put the decoding into its own small function and let it return a made-up user for now. The dependency and the routes already have their final form, so later you replace only this function.

```python
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

class User(BaseModel):
    username: str
    email: str | None = None

def fake_decode_token(token: str) -> User:
    return User(username=token + "-fake", email="test@example.com")

async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    return fake_decode_token(token)

@app.get("/profile")
async def read_profile(user: Annotated[User, Depends(get_current_user)]) -> User:
    return user
```

Any text after `Bearer` in the `Authorization` header is accepted, so this gives no protection at all. Use it only on your own machine and never deploy it.

---

## 151. My FastAPI route has a Pydantic model parameter for the logged-in user. Why is it not read from the request body?

[Get Current User > Inject the current user](https://fastapi.tiangolo.com/tutorial/security/get-current-user/)

Because the parameter uses `Depends()`. FastAPI then takes the value from the dependency. Without `Depends()` FastAPI would treat a parameter with a Pydantic model type as the request body.

```python
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

class User(BaseModel):
    username: str

class Note(BaseModel):
    text: str

async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    return User(username=f"user-of-{token}")  # demo only, checks nothing

@app.post("/notes")
async def create_note(note: Note, user: Annotated[User, Depends(get_current_user)]):
    return {"text": note.text, "author": user.username}
```

Here `note` is the JSON body and `user` comes from the token. Declaring the type `User` still helps you: inside the function you get completion and type checks.

---

## 152. How can my FastAPI login route take the username and password as form fields instead of JSON?

[Simple OAuth2 with Password and Bearer > Code to get the `username` and `password` > `OAuth2PasswordRequestForm`](https://fastapi.tiangolo.com/tutorial/security/simple-oauth2/)

Declare a parameter of type `OAuth2PasswordRequestForm` with an empty `Depends()`. FastAPI then reads `username` and `password` from the form data.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import OAuth2PasswordRequestForm

app = FastAPI()

members = {"alice": "fakehashedsecret"}


def fake_hash_password(password: str) -> str:
    return "fakehashed" + password


@app.post("/login")
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    if members.get(form.username) != fake_hash_password(form.password):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    return {"message": f"Welcome, {form.username}"}
```

The client has to use exactly these two field names, and form data needs the package `python-multipart`. The fake hash only keeps the example short: use a real password hash such as Argon2.

---

## 153. Which error should my FastAPI login route raise when the username is unknown or the password is wrong?

[Simple OAuth2 with Password and Bearer > Code to get the `username` and `password` > Use the form data](https://fastapi.tiangolo.com/tutorial/security/simple-oauth2/)

Raise `HTTPException` with status 400 and use the same message for both cases. The answer then does not reveal which usernames exist.

```python
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

app = FastAPI()

password_hashes = {"johndoe": "fakehashedsecret"}


def fake_hash_password(password: str) -> str:
    return "fakehashed" + password


@app.post("/token")
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    stored = password_hashes.get(form.username)
    if stored is None or stored != fake_hash_password(form.password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect username or password",
        )
    return {"access_token": form.username, "token_type": "bearer"}
```

OAuth2 uses 400 for wrong login data. The hash and the token are fakes: replace them with a real password hash and a signed token.

---

## 154. How does the Authorize button in the FastAPI docs know which route checks my username and password?

[Simple OAuth2 with Password and Bearer > Return the token](https://fastapi.tiangolo.com/tutorial/security/simple-oauth2/)

From the `tokenUrl` of `OAuth2PasswordBearer`. The docs page sends the login form to that URL.

```python
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
tokens: dict[str, str] = {}


@app.post("/token")
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    if (form.username, form.password) != ("alice", "demo"):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    token = secrets.token_urlsafe(32)
    tokens[token] = form.username
    return {"access_token": token, "token_type": "bearer"}


@app.get("/me")
async def read_me(token: Annotated[str, Depends(oauth2_scheme)]):
    if token not in tokens:
        raise HTTPException(status_code=401, detail="Invalid token")
    return {"username": tokens[token]}
```

`tokenUrl` only describes the route: you write `/token` yourself, and both have to match. The fixed login is only a demo.

---

## 155. My FastAPI user records are dicts with a password hash. How do I load them into models without returning the hash?

[Simple OAuth2 with Password and Bearer > Update the dependencies](https://fastapi.tiangolo.com/tutorial/security/simple-oauth2/)

Put the public fields in one model and add the hash in a subclass. Unpack the dict into the subclass with `**`, and use the public model as the return type of the route.

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

records = {
    "alice": {
        "username": "alice",
        "email": "alice@example.com",
        "hashed_password": "not-a-real-hash",
    }
}


class User(BaseModel):
    username: str
    email: str | None = None


class UserInDB(User):
    hashed_password: str


def get_user(username: str) -> UserInDB | None:
    if username in records:
        return UserInDB(**records[username])
    return None


@app.get("/users/{username}")
async def read_user(username: str) -> User:
    user = get_user(username)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user
```

FastAPI filters the response with `User`, so `hashed_password` stays on the server.

---

## 156. My FastAPI route returns thousands of sensor readings in one go. How can clients process the first ones before the last are ready?

[Stream JSON Lines > Stream JSON Lines with FastAPI](https://fastapi.tiangolo.com/tutorial/stream-json-lines/)

Use `yield` for each reading instead of returning a list. FastAPI then streams the readings as JSON Lines, with one JSON object on each line.

```python
import asyncio
from collections.abc import AsyncIterable

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Reading(BaseModel):
    sensor_id: int
    celsius: float


@app.get("/readings/stream")
async def stream_readings() -> AsyncIterable[Reading]:
    for number in range(100):
        await asyncio.sleep(0.01)  # stands for slow work
        yield Reading(sensor_id=number, celsius=20.5)
```

The client has to read the response line by line and parse each line on its own, because the body is not one JSON array. It works in a plain `def` route too, with the return type `Iterable[Reading]`.

---

## 157. Which return type belongs on an `async def` FastAPI route that yields one Pydantic object after another?

[Stream JSON Lines > Stream JSON Lines with FastAPI](https://fastapi.tiangolo.com/tutorial/stream-json-lines/)

Use `AsyncIterable` from `collections.abc` with the model of a single object, for example `AsyncIterable[Bid]`. FastAPI sends every object that you yield as one line of JSON.

```python
from collections.abc import AsyncIterable

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Bid(BaseModel):
    bidder: str
    amount: float


BIDS = [
    Bid(bidder="Rosa", amount=120.0),
    Bid(bidder="Ali", amount=135.5),
]


@app.get("/auction/bids/stream")
async def stream_bids() -> AsyncIterable[Bid]:
    for bid in BIDS:
        yield bid
```

Do not write `list[Bid]`, because the function never returns a list. `AsyncIterable` belongs to `async def`; for a plain `def` function the right type is `Iterable[Bid]`.

---

## 158. My FastAPI route yields rows from a blocking database driver, so it is a plain `def`. How do I annotate it?

[Stream JSON Lines > Stream JSON Lines with FastAPI > Non-async *path operation functions*](https://fastapi.tiangolo.com/tutorial/stream-json-lines/)

Use `Iterable` from `collections.abc` with the model of one row, for example `Iterable[Book]`. `AsyncIterable` is only for routes with `async def`.

```python
import time
from collections.abc import Iterable, Iterator

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Book(BaseModel):
    id: int
    title: str


def fetch_rows() -> Iterator[tuple[int, str]]:
    for row in [(1, "Dune"), (2, "Emma")]:
        time.sleep(0.1)  # stands for a blocking driver
        yield row


@app.get("/books/stream")
def stream_books() -> Iterable[Book]:
    for book_id, title in fetch_rows():
        yield Book(id=book_id, title=title)
```

FastAPI streams the books as JSON Lines, the same as for an async route. It iterates over a plain `def` generator in worker threads, so the slow driver does not block other requests.

---

## 159. Can I yield plain dicts with dates from a FastAPI route, without a Pydantic model or a return type?

[Stream JSON Lines > Stream JSON Lines with FastAPI > No Return Type](https://fastapi.tiangolo.com/tutorial/stream-json-lines/)

Yes. Without a return type FastAPI converts every yielded object with `jsonable_encoder` and sends the result as JSON Lines.

```python
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI

app = FastAPI()

START = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)


@app.get("/departures/stream")
async def stream_departures():
    for number in range(3):
        yield {
            "train": f"R{number + 1}",
            "leaves_at": START + timedelta(minutes=30 * number),
        }
```

The dates arrive as ISO 8601 strings, one JSON object on each line. The docs cannot show the fields of the dicts in this case. If you want that, yield a Pydantic model and declare `AsyncIterable[Model]` as the return type.

---

## 160. Do my tests have to be `async def` when the FastAPI routes they call are `async def`?

[Testing > Using `TestClient`](https://fastapi.tiangolo.com/tutorial/testing/)

No. With `TestClient` the test functions are normal `def` functions, and you call the client without `await`. It works for `async def` routes too.

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

app = FastAPI()


@app.get("/rooms/{room_id}")
async def read_room(room_id: int):
    return {"room_id": room_id, "free": True}


client = TestClient(app)


def test_read_room():
    response = client.get("/rooms/12")
    assert response.status_code == 200
    assert response.json() == {"room_id": 12, "free": True}
```

Run it with `pytest`, which finds functions whose names start with `test_`. `TestClient` needs the package `httpx`, so add it to your project first.

---

## 161. Where do I put the tests of a FastAPI project, and how do they import the app?

[Testing > Separating tests > Testing file](https://fastapi.tiangolo.com/tutorial/testing/)

Put `test_main.py` next to `main.py` in the same package, for example the folder `app` with an `__init__.py`. Then the test file can use the relative import `from .main import app`.

```python
# File app/main.py
from fastapi import FastAPI

app = FastAPI()


@app.get("/health")
async def read_health():
    return {"status": "ok"}


# File app/test_main.py, add this line there: from .main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_read_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
```

The block shows both files together, so split it at the second comment. Do not forget the empty `__init__.py`: without it the folder is not a package for `pytest`, and the relative import fails.

---

## 162. How can one FastAPI route check a secret header and also refuse a booking whose ID already exists?

[Testing > Testing: extended example > Extended **FastAPI** app file](https://fastapi.tiangolo.com/tutorial/testing/)

Read the header with a `Header()` parameter and raise an `HTTPException` for each problem: 400 for a wrong token and 409 (conflict) for an ID that is taken.

```python
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI()
SECRET_TOKEN = "change-me"


class Booking(BaseModel):
    id: str
    guest: str


bookings: dict[str, Booking] = {}


@app.post("/bookings/")
async def create_booking(
    booking: Booking, x_token: Annotated[str, Header()]
) -> Booking:
    if x_token != SECRET_TOKEN:
        raise HTTPException(status_code=400, detail="Invalid X-Token header")
    if booking.id in bookings:
        raise HTTPException(status_code=409, detail="Booking already exists")
    bookings[booking.id] = booking
    return booking
```

The parameter `x_token` reads the header `X-Token`. Check the token first, so that a stranger cannot find out which IDs exist. If the header is missing, FastAPI answers 422 by itself.

---

## 163. How do I send a header and a JSON body in a FastAPI test and check the error response?

[Testing > Testing: extended example > Extended testing file](https://fastapi.tiangolo.com/tutorial/testing/)

Pass `headers=` and `json=` to the `TestClient` call, then compare `response.status_code` and `response.json()` with what you expect.

```python
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

app = FastAPI()


class Invoice(BaseModel):
    number: str
    total: float


@app.post("/invoices/")
async def create_invoice(invoice: Invoice, x_token: Annotated[str, Header()]):
    if x_token != "right-token":
        raise HTTPException(status_code=400, detail="Invalid X-Token header")
    return invoice


client = TestClient(app)


def test_wrong_token():
    response = client.post(
        "/invoices/",
        headers={"X-Token": "wrong-token"},
        json={"number": "A-1", "total": 10.5},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid X-Token header"}
```

FastAPI puts the text of an `HTTPException` under the key `detail`. The arguments are the same as in `httpx`, so its documentation helps with other kinds of requests.
