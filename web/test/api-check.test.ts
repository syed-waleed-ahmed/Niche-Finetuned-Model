import { describe, expect, it } from "vitest";

import { parseApiCheck } from "../src/api/check";
import { describeCheck } from "../src/state/apiCheck";
import { MISSING_IMPORT, WRONG_ARGUMENT, answered, checkOf } from "./helpers";

describe("parseApiCheck", () => {
  it("reads a check, with and without problems", () => {
    expect(parseApiCheck(checkOf(WRONG_ARGUMENT, MISSING_IMPORT))).toEqual(checkOf(WRONG_ARGUMENT, MISSING_IMPORT));
    expect(parseApiCheck(checkOf())).toEqual(checkOf());
  });

  it("is null when nothing was checked", () => {
    expect(parseApiCheck(null)).toBeNull();
    expect(parseApiCheck(undefined)).toBeNull();
  });

  it("keeps a kind it does not know", () => {
    const check = checkOf({ ...WRONG_ARGUMENT, kind: "removed_name" });
    expect(parseApiCheck(check)).toEqual(check);
  });

  it("keeps the fields it knows, and at most three similar names", () => {
    const problem = { ...WRONG_ARGUMENT, similar: ["a", "b", "c", "d"], line: 3 };
    expect(parseApiCheck({ fastapi_version: "0.169.2", problems: [problem], took_ms: 4 })).toEqual(
      checkOf({ ...WRONG_ARGUMENT, similar: ["a", "b", "c"] }),
    );
  });

  it("accepts a problem without the fields that are empty", () => {
    const { kind, message } = WRONG_ARGUMENT;
    const bare = checkOf({ kind, message, similar: [], fix: null });
    expect(parseApiCheck({ fastapi_version: "0.169.2", problems: [{ kind, message }] })).toEqual(bare);
    expect(parseApiCheck({ fastapi_version: "0.169.2", problems: [{ kind, message, fix: "" }] })).toEqual(bare);
  });

  it.each([
    ["a text", "ok"],
    ["a list", [WRONG_ARGUMENT]],
    ["no version", { problems: [] }],
    ["an empty version", { fastapi_version: "", problems: [] }],
    ["no problems", { fastapi_version: "0.169.2" }],
    ["problems that are not a list", { fastapi_version: "0.169.2", problems: { 0: WRONG_ARGUMENT } }],
    ["a problem that is a text", { fastapi_version: "0.169.2", problems: ["wrong"] }],
    ["a problem that is null", { fastapi_version: "0.169.2", problems: [WRONG_ARGUMENT, null] }],
    ["no kind", { fastapi_version: "0.169.2", problems: [{ ...WRONG_ARGUMENT, kind: undefined }] }],
    ["an empty message", { fastapi_version: "0.169.2", problems: [{ ...WRONG_ARGUMENT, message: " " }] }],
    ["a message that is not a text", { fastapi_version: "0.169.2", problems: [{ ...WRONG_ARGUMENT, message: {} }] }],
    ["similar names that are not texts", { fastapi_version: "0.169.2", problems: [{ ...WRONG_ARGUMENT, similar: [1] }] }],
    ["a fix that is not a text", { fastapi_version: "0.169.2", problems: [{ ...WRONG_ARGUMENT, fix: ["import x"] }] }],
  ])("counts as absent with %s", (_, value) => {
    expect(parseApiCheck(value)).toBeNull();
  });
});

describe("describeCheck", () => {
  const report = (...problems: Parameters<typeof checkOf>) =>
    describeCheck(answered("q", "a", { apiCheck: checkOf(...problems) }));

  it("says nothing without a finding", () => {
    expect(describeCheck(answered("q", "a"))).toBeNull();
    expect(report()).toBeNull();
  });

  it("is a hint when only imports are missing", () => {
    expect(report(MISSING_IMPORT)).toMatchObject({
      tone: "hint",
      title: "Add the missing import before you use this code",
    });
    expect(report(MISSING_IMPORT, MISSING_IMPORT)).toMatchObject({
      tone: "hint",
      title: "Add the missing imports before you use this code",
    });
  });

  it.each([
    "unknown_name",
    "unknown_argument",
    "unknown_attribute",
    "wrong_call",
    "invalid_code",
    "a_kind_of_later",
  ])("is a warning with a problem of kind %s", (kind) => {
    const problem = { ...WRONG_ARGUMENT, kind };
    const title = "Correct this code before you use it";
    expect(report(problem)).toMatchObject({ tone: "warn", title });
    expect(report(MISSING_IMPORT, problem)).toMatchObject({ tone: "warn", title });
  });

  it("waits for the end of the answer", () => {
    const apiCheck = checkOf(WRONG_ARGUMENT);
    for (const status of ["pending", "streaming", "stopped", "error"] as const) {
      expect(describeCheck(answered("q", "a", { status, apiCheck }))).toBeNull();
    }
  });
});
