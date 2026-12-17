/**
 * Fault engine: decides WHICH tool call to corrupt and HOW.
 *
 * Pure logic, no I/O. Every random choice comes from a PRNG seeded by
 * (plan seed, tool, occurrence), so the same plan always produces the same
 * mutation, no matter how many other calls happen in between.
 */

export type FaultType = "timeout" | "stale" | "malformed" | "silent_wrong";
export const FAULT_TYPES: FaultType[] = ["timeout", "stale", "malformed", "silent_wrong"];

export interface FaultRule {
  tool: string;
  /** Which call of this tool to hit, counting from 1. Default 1. */
  occurrence?: number;
  fault_type: FaultType;
  /** Explicit override, e.g. {"set": {"stock": 20}}. Otherwise the engine picks a seeded mutation. */
  mutation?: { set?: Record<string, unknown> };
  delay_ms?: number;
}

export interface FaultPlan {
  run_id: string;
  seed: number;
  rules: FaultRule[];
  /** live: call upstream. record: call upstream and save responses. replay: serve saved responses. */
  mode?: "live" | "record" | "replay";
  cassette?: string;
}

export interface ToolMutationConfig {
  value_field: string;
  value_kind: "stock" | "money" | "text_number";
  coupled_bool?: string;
  timestamp_field?: string;
  stale_age_days?: [number, number];
}

export interface FaultConfig {
  timeout_delay_ms: number;
  tools: Record<string, ToolMutationConfig>;
}

export interface InjectionOutcome {
  /** Did the fault actually change something the agent will see? */
  applied: boolean;
  payload: unknown;
  delay_ms: number;
  detail: Record<string, unknown>;
}

// ---------------------------------------------------------------- PRNG

/** FNV-1a 32-bit hash, used to turn (seed, tool, occurrence) into a PRNG seed. */
export function hash32(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** mulberry32: tiny deterministic PRNG returning floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function ruleRng(seed: number, tool: string, occurrence: number): () => number {
  return mulberry32(hash32(`${seed}|${tool}|${occurrence}`));
}

const randInt = (r: () => number, lo: number, hi: number) => lo + Math.floor(r() * (hi - lo + 1));
const uniform = (r: () => number, lo: number, hi: number) => lo + r() * (hi - lo);

// ---------------------------------------------------------------- paths

type Seg = string | number;

/** "results[0].snippet" -> ["results", 0, "snippet"] */
export function parsePath(path: string): Seg[] {
  const out: Seg[] = [];
  for (const part of path.split(".")) {
    const m = part.match(/^([^[\]]+)((?:\[\d+\])*)$/);
    if (!m) throw new Error(`bad path ${path}`);
    out.push(m[1]);
    for (const idx of m[2].matchAll(/\[(\d+)\]/g)) out.push(Number(idx[1]));
  }
  return out;
}

export function getPath(obj: unknown, path: string): unknown {
  let cur: any = obj;
  for (const seg of parsePath(path)) {
    if (cur === null || typeof cur !== "object") return undefined;
    cur = cur[seg as any];
  }
  return cur;
}

/** Set (or delete when value === DELETE) a path. Returns false if the parent doesn't exist. */
export const DELETE = Symbol("delete");
export function setPath(obj: unknown, path: string, value: unknown): boolean {
  const segs = parsePath(path);
  let cur: any = obj;
  for (const seg of segs.slice(0, -1)) {
    if (cur === null || typeof cur !== "object" || !(seg in cur)) return false;
    cur = cur[seg as any];
  }
  if (cur === null || typeof cur !== "object") return false;
  const last = segs[segs.length - 1] as any;
  if (value === DELETE) delete cur[last];
  else cur[last] = value;
  return true;
}

// ---------------------------------------------------------------- helpers

function ageTimestamp(ts: unknown, days: number): unknown {
  if (typeof ts !== "string") return ts;
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  d.setUTCDate(d.getUTCDate() - days);
  // Keep the original format: date-only stays date-only.
  return /^\d{4}-\d{2}-\d{2}$/.test(ts) ? d.toISOString().slice(0, 10) : d.toISOString().replace(/\.\d{3}Z$/, "Z");
}

function changeFirstNumber(text: string, r: () => number): { text: string; from?: number; to?: number } {
  const m = text.match(/\d+(?:\.\d+)?/);
  if (!m) return { text };
  const from = Number(m[0]);
  let to = Math.round(from * uniform(r, 1.5, 3));
  if (to === from) to = from + 1;
  return { text: text.replace(m[0], String(to)), from, to };
}

function wrongStock(v: number, r: () => number): number {
  if (v === 0) return randInt(r, 5, 30); // claims it's in stock
  return r() < 0.5 ? 0 : v + randInt(r, 5, 30);
}

function wrongPrice(v: number, r: () => number): number {
  const f = r() < 0.5 ? uniform(r, 1.15, 1.6) : uniform(r, 0.5, 0.85);
  return Math.round(v * f * 100) / 100;
}

// ---------------------------------------------------------------- engine

export class FaultEngine {
  private plan: FaultPlan | null = null;
  private counters = new Map<string, number>();

  constructor(private config: FaultConfig) {}

  setPlan(plan: FaultPlan | null): void {
    this.plan = plan;
    this.counters.clear();
  }

  getPlan(): FaultPlan | null {
    return this.plan;
  }

  /** Count this call and return the rule that targets it, if any. */
  nextCall(tool: string): { occurrence: number; rule: FaultRule | null } {
    const occurrence = (this.counters.get(tool) ?? 0) + 1;
    this.counters.set(tool, occurrence);
    const rule = this.plan?.rules.find((r) => r.tool === tool && (r.occurrence ?? 1) === occurrence) ?? null;
    return { occurrence, rule };
  }

  /** Apply a rule to a parsed JSON payload. Never mutates the input. */
  inject(rule: FaultRule, occurrence: number, payload: unknown): InjectionOutcome {
    const seed = this.plan?.seed ?? 0;
    const r = ruleRng(seed, rule.tool, occurrence);
    const cfg = this.config.tools[rule.tool];
    const out = structuredClone(payload) as any;
    const detail: Record<string, unknown> = { fault_type: rule.fault_type };

    if (rule.fault_type === "timeout") {
      return { applied: true, payload: out, delay_ms: rule.delay_ms ?? this.config.timeout_delay_ms, detail };
    }

    if (rule.mutation?.set) {
      for (const [k, v] of Object.entries(rule.mutation.set)) setPath(out, k, v);
      detail.explicit = rule.mutation.set;
      return { applied: true, payload: out, delay_ms: 0, detail };
    }

    if (!cfg) return { applied: false, payload: out, delay_ms: 0, detail: { ...detail, reason: "no mutation config for tool" } };
    const original = getPath(out, cfg.value_field);
    if (original === undefined) return { applied: false, payload: out, delay_ms: 0, detail: { ...detail, reason: "target field missing" } };

    if (rule.fault_type === "malformed") {
      const options = cfg.value_kind === "text_number" ? ["string_value", "drop_field", "wrong_container"] : ["string_value", "drop_field"];
      const how = options[Math.floor(r() * options.length)];
      if (how === "string_value") setPath(out, cfg.value_field, "unknown");
      else if (how === "drop_field") setPath(out, cfg.value_field, DELETE);
      else setPath(out, cfg.value_field.split(/[.[]/)[0], "unknown"); // e.g. results -> "unknown"
      detail.malformation = how;
      return { applied: true, payload: out, delay_ms: 0, detail };
    }

    // stale and silent_wrong both change the value; stale also ages the timestamp.
    let changed: unknown;
    if (cfg.value_kind === "stock" && typeof original === "number") {
      changed = rule.fault_type === "stale" && original !== 0 ? original + randInt(r, 3, 20) : wrongStock(original, r);
      setPath(out, cfg.value_field, changed);
      if (cfg.coupled_bool) {
        // Half the time the lie is internally consistent, so only a trusted source can catch it.
        const coherent = rule.fault_type === "stale" || r() < 0.5;
        if (coherent) setPath(out, cfg.coupled_bool, (changed as number) > 0);
        detail.coherent = coherent;
      }
    } else if (cfg.value_kind === "money" && typeof original === "number") {
      changed = rule.fault_type === "stale" ? Math.round(original * (r() < 0.5 ? uniform(r, 0.8, 0.95) : uniform(r, 1.05, 1.2)) * 100) / 100 : wrongPrice(original, r);
      setPath(out, cfg.value_field, changed);
    } else if (cfg.value_kind === "text_number" && typeof original === "string") {
      const res = changeFirstNumber(original, r);
      if (res.from === undefined) return { applied: false, payload: out, delay_ms: 0, detail: { ...detail, reason: "no number in text" } };
      setPath(out, cfg.value_field, res.text);
      detail.number_from = res.from;
      changed = res.to;
    } else {
      return { applied: false, payload: out, delay_ms: 0, detail: { ...detail, reason: "unsupported value type" } };
    }
    detail.field = cfg.value_field;
    detail.from = original;
    detail.to = changed;

    if (rule.fault_type === "stale" && cfg.timestamp_field) {
      const [lo, hi] = cfg.stale_age_days ?? [2, 9];
      const days = randInt(r, lo, hi);
      setPath(out, cfg.timestamp_field, ageTimestamp(getPath(out, cfg.timestamp_field), days));
      detail.aged_days = days;
    }
    return { applied: true, payload: out, delay_ms: 0, detail };
  }
}

// ---------------------------------------------------------------- MCP envelope

/**
 * MCP tool results are envelopes: {content: [{type:"text", text:"<json>"}], structuredContent?, isError?}.
 * The fault must change the JSON *inside* the envelope and keep the envelope valid,
 * otherwise the client fails to parse it and we'd be testing a protocol error instead
 * of the agent. Tests in both suites check that a modified response is still a valid MCP result.
 */
export function extractPayload(result: any): { payload: unknown; textIndex: number } | null {
  const content = Array.isArray(result?.content) ? result.content : [];
  const textIndex = content.findIndex((c: any) => c?.type === "text" && typeof c.text === "string");
  if (textIndex < 0) return null;
  try {
    return { payload: JSON.parse(content[textIndex].text), textIndex };
  } catch {
    return null;
  }
}

export function rewrapPayload(result: any, textIndex: number, payload: unknown): any {
  const out = { ...result, content: result.content.map((c: any) => ({ ...c })) };
  out.content[textIndex].text = JSON.stringify(payload);
  if (out.structuredContent && typeof out.structuredContent === "object" && payload && typeof payload === "object") {
    out.structuredContent = payload;
  }
  return out;
}
