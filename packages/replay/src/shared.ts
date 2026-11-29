// Opt-in, anonymous replay results (Action input share-results: true). Only counts leave the runner: which model was
// switched to which, how many prompts came out same / changed / broken / error, and how often each kind of reason
// appeared. Never prompt IDs, prompt text, answers, code, file paths or the repository's name. Pooled across teams,
// these counts show which model switches tend to break what, before anyone runs their own test.
import type { ReplayReport } from "./report.js";
import type { ReasonCode } from "./verdict.js";

export const SHARE_URL = "https://aichangeguard.com/api/replay-stats";

export const REASON_CODES: readonly ReasonCode[] = [
  "calls-failing",
  "format-broken",
  "tool-change",
  "tool-args-missing",
  "missing-text",
  "new-refusal",
  "answer-drift",
];

export interface SharedReplay {
  v: 1;
  /** provider:model, as the replay was asked to call them. */
  oldModel: string;
  newModel: string;
  runs: number;
  prompts: number;
  totals: { same: number; changed: number; broken: number; error: number };
  /** How many prompts had each kind of reason (a prompt counts once per kind). */
  reasons: Partial<Record<ReasonCode, number>>;
  /** The provider served a different model than the one asked for, at least once. */
  rerouted: boolean;
}

/** The counts that may be shared, and nothing else. */
export function shareableReplay(report: ReplayReport): SharedReplay {
  const reasons: Partial<Record<ReasonCode, number>> = {};
  for (const item of report.items) {
    for (const code of new Set(item.reasons.map((r) => r.code))) reasons[code] = (reasons[code] ?? 0) + 1;
  }
  return {
    v: 1,
    oldModel: report.oldModel,
    newModel: report.newModel,
    runs: report.runs,
    prompts: report.items.length,
    totals: { same: report.totals.same, changed: report.totals.changed, broken: report.totals.broken, error: report.totals.error },
    reasons,
    rerouted: report.reroutes.length > 0,
  };
}

const MODEL_REF = /^[a-z][a-z0-9-]{0,30}:[A-Za-z0-9][A-Za-z0-9._:/@-]{0,119}$/;
const count = (n: unknown, max = 100_000): n is number => Number.isInteger(n) && (n as number) >= 0 && (n as number) <= max;

/** Strict check of what a receiver accepts: exactly these fields, sane sizes, known reason codes. */
export function isSharedReplay(value: unknown): value is SharedReplay {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  const keys = Object.keys(v).sort().join(",");
  if (keys !== "newModel,oldModel,prompts,reasons,rerouted,runs,totals,v") return false;
  if (v.v !== 1 || typeof v.rerouted !== "boolean") return false;
  if (typeof v.oldModel !== "string" || typeof v.newModel !== "string" || !MODEL_REF.test(v.oldModel) || !MODEL_REF.test(v.newModel)) return false;
  if (!count(v.runs, 100) || v.runs === 0 || !count(v.prompts, 10_000) || v.prompts === 0) return false;
  const t = v.totals as Record<string, unknown> | null;
  if (typeof t !== "object" || t === null || Object.keys(t).sort().join(",") !== "broken,changed,error,same") return false;
  if (![t.same, t.changed, t.broken, t.error].every((n) => count(n, 10_000))) return false;
  if ((t.same as number) + (t.changed as number) + (t.broken as number) + (t.error as number) !== v.prompts) return false;
  const r = v.reasons as Record<string, unknown> | null;
  if (typeof r !== "object" || r === null || Array.isArray(r)) return false;
  return Object.entries(r).every(([code, n]) => (REASON_CODES as readonly string[]).includes(code) && count(n, v.prompts as number));
}

/** Sends the counts; never throws and never fails the step (a 5-second limit, then it gives up quietly). */
export async function shareReplay(summary: SharedReplay, fetchFn: typeof fetch = fetch, url = SHARE_URL): Promise<boolean> {
  try {
    const res = await fetchFn(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(summary),
      signal: AbortSignal.timeout(5_000),
    });
    return res.ok;
  } catch {
    return false;
  }
}
