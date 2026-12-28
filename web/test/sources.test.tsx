import { render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SourceLinks, SourceList } from "../src/components/Sources";

const source = { url: "https://fastapi.tiangolo.com/x/", heading: "X", score: 0.8 };
const items = () => screen.getAllByRole("listitem") as HTMLLIElement[];

afterEach(() => {
  vi.restoreAllMocks();
});

describe.each([
  ["under the answer", SourceLinks, ".cited__number"],
  ["in the details", SourceList, ".source__number"],
])("sources %s", (_, View, number) => {
  const numbers = () => items().map((li) => li.querySelector(number)?.textContent);

  it("have the numbers the answer refers to", () => {
    render(<View sources={[{ ...source, number: 1 }, { ...source, number: 3 }]} />);
    expect(numbers()).toEqual(["1", "3"]);
    expect(items().map((li) => li.value)).toEqual([1, 3]);
  });

  it("are counted when the server does not number them", () => {
    render(<View sources={[source, { ...source, heading: "Y" }]} />);
    expect(numbers()).toEqual(["1", "2"]);
  });

  it("are named without the code marks of their headings", () => {
    render(<View sources={[{ ...source, heading: "Static Files - `StaticFiles`" }]} />);
    expect(screen.getByRole("link", { name: /^\d*Static Files - StaticFiles/ })).toBeInTheDocument();
  });

  it("may be two passages of one section", () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    render(<View sources={[source, source]} />);
    expect(items()).toHaveLength(2);
    expect(error).not.toHaveBeenCalled();
  });

  it("link to the documentation in a new tab", () => {
    render(<View sources={[source]} />);
    const link = within(items()[0] as HTMLElement).getByRole("link", { name: /X/ });
    expect(link).toHaveAttribute("href", source.url);
    expect(link).toHaveAttribute("rel", expect.stringContaining("noreferrer"));
  });
});

it("the details show the address and the similarity", () => {
  render(<SourceList sources={[source]} />);
  expect(items()[0]).toHaveTextContent("fastapi.tiangolo.com/x");
  expect(items()[0]).toHaveTextContent("Similarity 0.80");
});
