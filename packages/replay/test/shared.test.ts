import { describe, expect, it } from "vitest";
import { isSharedReplay, type SharedReplay } from "../src/shared.js";

const good: SharedReplay = {
  v: 1,
  oldModel: "openai:gpt-4o",
  newModel: "openai:gpt-6-luna",
  runs: 3,
  prompts: 10,
  totals: { same: 7, changed: 2, broken: 1, error: 0 },
  reasons: { "answer-drift": 2, "format-broken": 1 },
  rerouted: false,
};

describe("shared replay counts", () => {
  it("accepts exactly the counts and nothing else", () => {
    expect(isSharedReplay(good)).toBe(true);
    expect(isSharedReplay({ ...good, repo: "acme/bot" })).toBe(false);
    expect(isSharedReplay({ ...good, items: [] })).toBe(false);
    expect(isSharedReplay({ ...good, totals: { ...good.totals, extra: 1 } })).toBe(false);
  });

  it("refuses counts that don't add up, unknown reasons and odd model names", () => {
    expect(isSharedReplay({ ...good, prompts: 11 })).toBe(false);
    expect(isSharedReplay({ ...good, reasons: { "made-up": 1 } })).toBe(false);
    expect(isSharedReplay({ ...good, reasons: { "answer-drift": 11 } })).toBe(false);
    expect(isSharedReplay({ ...good, oldModel: "gpt-4o" })).toBe(false);
    expect(isSharedReplay({ ...good, newModel: "openai:<script>" })).toBe(false);
    expect(isSharedReplay({ ...good, runs: 0 })).toBe(false);
    expect(isSharedReplay({ ...good, totals: { ...good.totals, same: -1 } })).toBe(false);
    expect(isSharedReplay(null)).toBe(false);
  });
});
