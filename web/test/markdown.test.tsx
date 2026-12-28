import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { Markdown, pathOperations } from "../src/components/Markdown";

describe("pathOperations", () => {
  it("names each decorated route by method and path, in order", () => {
    const code = [
      "from fastapi import APIRouter, FastAPI",
      "",
      "app = FastAPI()",
      "router = APIRouter()",
      "",
      '@app.post("/items/", status_code=201)',
      "async def create_item(name: str): ...",
      "",
      "@router.get(path='/items/{item_id}')",
      "async def read_item(item_id: int): ...",
      "",
      '@app.websocket("/ws")',
      "async def feed(ws): ...",
    ].join("\n");
    expect(pathOperations(code)).toEqual([
      { method: "POST", path: "/items/" },
      { method: "GET", path: "/items/{item_id}" },
      { method: "WS", path: "/ws" },
    ]);
  });

  it("reads a decorator whose arguments start on the next line", () => {
    expect(pathOperations('@app.put(\n    "/users/{id}",\n    response_model=User,\n)')).toEqual([
      { method: "PUT", path: "/users/{id}" },
    ]);
  });

  it("lists a repeated route once", () => {
    expect(pathOperations('@app.get("/")\ndef a(): ...\n@app.get("/")\ndef b(): ...')).toEqual([
      { method: "GET", path: "/" },
    ]);
  });

  it("ignores calls and decorators that are not path operations", () => {
    const code = [
      'response = client.get("/items/")',
      "@lru_cache",
      '@app.middleware("http")',
      '@app.exception_handler(ValueError)',
      '# @app.get("/commented")',
    ].join("\n");
    expect(pathOperations(code)).toEqual([]);
  });
});

describe("code blocks", () => {
  it("label the path operations their code declares", async () => {
    const text = '```python\n@app.post("/items/")\nasync def create(): ...\n```';
    render(<Markdown text={text} />);
    const list = await screen.findByRole("list", { name: "Path operations in this code" });
    expect(within(list).getByRole("listitem")).toHaveTextContent("POST /items/");
  });

  it("show no label for code without routes", () => {
    render(<Markdown text={"```bash\npip install fastapi\n```"} />);
    expect(screen.queryByRole("list", { name: "Path operations in this code" })).toBeNull();
    expect(screen.getByRole("button", { name: "Copy code" })).toBeInTheDocument();
  });

  it("name their language, however the model spells it", () => {
    render(<Markdown text={"```py\nx = 1\n```\n\n```sh\nls\n```\n\n```\nplain\n```"} />);
    expect([...document.querySelectorAll(".codeblock__lang")].map((el) => el.textContent)).toEqual([
      "Python",
      "Shell",
      "Code",
    ]);
  });

  it("offer to wrap lines only where a line is too long", async () => {
    render(<Markdown text={"```python\nx = 1\n```"} />);
    expect(screen.queryByRole("button", { name: "Wrap" })).toBeNull();
    cleanup();

    Object.defineProperty(HTMLElement.prototype, "scrollWidth", { configurable: true, get: () => 900 });
    try {
      render(<Markdown text={"```python\nx = 1\n```"} />);
      const wrap = screen.getByRole("button", { name: "Wrap" });
      await userEvent.click(wrap);
      expect(wrap).toHaveAttribute("aria-pressed", "true");
      expect(document.querySelector("pre")).toHaveClass("wrap");
    } finally {
      Reflect.deleteProperty(HTMLElement.prototype, "scrollWidth");
    }
  });
});

describe("text", () => {
  it("ranks headings below the question, which is a second-level heading", () => {
    render(<Markdown text={"# Top\n\n### Third"} />);
    expect(screen.getByRole("heading", { name: "Top", level: 3 })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Third", level: 4 })).toBeInTheDocument();
  });

  it("does not run markup that the model writes", () => {
    render(<Markdown text={'<img src="x" onerror="alert(1)"> [link](javascript:alert(1))'} />);
    expect(document.querySelector("img")).toBeNull();
    expect(document.querySelector('a[href^="javascript"]')).toBeNull();
  });
});
