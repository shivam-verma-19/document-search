import { describe, expect, it } from "vitest";
import { getApiErrorMessage } from "./api-errors";

describe("getApiErrorMessage", () => {
  it("uses safe backend codes instead of exposing internal messages", () => {
    expect(
      getApiErrorMessage(503, {
        error: { code: "MODEL_UNAVAILABLE", message: "provider secret" },
      }),
    ).toBe("Answer generation is temporarily unavailable. Please try again.");
  });

  it("falls back to the HTTP status message for unknown codes", () => {
    expect(getApiErrorMessage(404, { error: { code: "UNKNOWN" } })).toBe(
      "The requested resource was not found.",
    );
  });
});
