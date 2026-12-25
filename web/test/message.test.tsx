import { render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Source } from "../src/api/types";
import { Message } from "../src/components/Message";
import { newAssistantTurn } from "../src/state/conversation";

function showSources(sources: Source[]) {
  render(
    <Message
      turn={{ ...newAssistantTurn("generate", true, 0), status: "done", finishedAt: 1, sources }}
      onRate={async () => null}
    />,
  );
  return within(screen.getByRole("region", { name: /Sources/ })).getAllByRole("listitem");
}

const source = { url: "https://fastapi.tiangolo.com/x/", heading: "X", score: 0.8 };

afterEach(() => {
  vi.restoreAllMocks();
});

describe("sources", () => {
  it("have the numbers the answer refers to", () => {
    const items = showSources([
      { ...source, number: 1 },
      { ...source, number: 3 },
    ]);
    expect(items.map((li) => li.querySelector(".source__index")?.textContent)).toEqual(["1", "3"]);
    expect(items.map((li) => (li as HTMLLIElement).value)).toEqual([1, 3]);
  });

  it("are counted when the answer comes from a server that does not number them", () => {
    const items = showSources([source, { ...source, heading: "Y" }]);
    expect(items.map((li) => li.querySelector(".source__index")?.textContent)).toEqual(["1", "2"]);
  });

  it("may be two passages of one section", () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    expect(showSources([source, source])).toHaveLength(2);
    expect(error).not.toHaveBeenCalled();
  });
});
