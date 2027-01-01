import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { App } from "../src/App";
import { EXAMPLE, HEALTH, doneEvent, install, json, sse, streamed, tokenEvent } from "./helpers";

const MODEL = "qwen2.5-coder-32b-instruct";
const BACKUP_HEALTH = { ...HEALTH, status: "backup", uses_adapter: false, model_version: MODEL, access: "public" };
const fromBackup = () =>
  sse([tokenEvent("Pass status_code=201."), doneEvent("req", "stop", 12, { model_version: MODEL, sources: [] })], {
    "x-request-id": "req",
    "x-served-by": "backup",
  });

describe("an answer of the backup model", () => {
  it("says who wrote it and cannot be rated, and the service says so too", async () => {
    install({ "/health": () => json(BACKUP_HEALTH), "/generate": fromBackup });
    const user = userEvent.setup();
    render(<App />);
    expect(
      await screen.findByText(`The fine-tuned model cannot be reached, so ${MODEL} answers`),
    ).toBeInTheDocument();
    expect(within(screen.getByRole("banner")).getByText("Backup model")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: EXAMPLE }));
    const notice = await screen.findByRole("region", { name: "Backup model" });
    expect(notice).toHaveTextContent(`could not be reached, so ${MODEL} answered`);
    expect(screen.getByRole("button", { name: "Copy answer as Markdown" })).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Rate this answer" })).toBeNull();
  });

  it("leaves the answers of the service as they are", async () => {
    install({ "/health": () => json({ ...HEALTH, access: "public" }), "/generate": () => streamed("Pass status_code=201.") });
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: EXAMPLE }));
    expect(await screen.findByRole("group", { name: "Rate this answer" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Backup model" })).toBeNull();
  });
});
