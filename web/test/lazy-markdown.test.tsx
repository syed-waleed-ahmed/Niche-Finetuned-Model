import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { LazyMarkdown, loadMarkdown } from "../src/components/LazyMarkdown";

it("formats an answer at once when the renderer is already there", async () => {
  await loadMarkdown();
  const { container } = render(<LazyMarkdown text="Use `Depends`." />);
  expect(screen.getByText("Depends").tagName).toBe("CODE");
  expect(container.querySelector(".md--plain")).toBeNull();
});
