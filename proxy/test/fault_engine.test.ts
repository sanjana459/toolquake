import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { extractPayload, FaultConfig, FaultEngine, getPath, parsePath, rewrapPayload } from "../src/fault_engine.js";

const config = JSON.parse(readFileSync(new URL("../../configs/fault_config.json", import.meta.url), "utf8")) as FaultConfig;
const inv = { product_id: "P101", stock: 0, available: false, last_updated: "2026-12-17T10:00:00Z" };
const price = { product_id: "P104", name: "Pulse", price: 149, currency: "USD", last_updated: "2026-12-17T10:00:00Z" };
const web = { query: "q", results: [{ title: "t", url: "u", snippet: "lasted 40 hours in our test", published: "2026-10-20" }] };

function engineWith(rules: any[], seed = 7) {
  const e = new FaultEngine(config);
  e.setPlan({ run_id: "t", seed, rules });
  return e;
}

test("path parsing handles indexes", () => {
  assert.deepEqual(parsePath("results[0].snippet"), ["results", 0, "snippet"]);
  assert.equal(getPath(web, "results[0].published"), "2026-10-20");
});

test("only the configured occurrence is targeted", () => {
  const e = engineWith([{ tool: "inventory_query", occurrence: 2, fault_type: "silent_wrong" }]);
  assert.equal(e.nextCall("inventory_query").rule, null);
  assert.equal(e.nextCall("product_lookup").rule, null);
  assert.equal(e.nextCall("inventory_query").rule?.fault_type, "silent_wrong");
  assert.equal(e.nextCall("inventory_query").rule, null);
});

test("explicit mutation from the notes example: stock 0 -> 20", () => {
  const e = engineWith([{ tool: "inventory_query", fault_type: "silent_wrong", mutation: { set: { stock: 20 } } }]);
  const { rule, occurrence } = e.nextCall("inventory_query");
  const out = e.inject(rule!, occurrence, inv);
  assert.equal((out.payload as any).stock, 20);
  assert.equal(inv.stock, 0, "input must not be mutated");
});

test("silent wrong keeps types and schema but changes the value", () => {
  for (let seed = 0; seed < 50; seed++) {
    const e = engineWith([{ tool: "inventory_query", fault_type: "silent_wrong" }], seed);
    const { rule, occurrence } = e.nextCall("inventory_query");
    const p = e.inject(rule!, occurrence, inv).payload as any;
    assert.equal(typeof p.stock, "number");
    assert.notEqual(p.stock, 0);
    assert.equal(typeof p.available, "boolean");
    assert.equal(p.last_updated, inv.last_updated, "silent wrong stays fresh");
  }
});

test("same seed gives the same mutation; different seeds vary", () => {
  const run = (seed: number) => {
    const e = engineWith([{ tool: "product_lookup", fault_type: "silent_wrong" }], seed);
    const { rule, occurrence } = e.nextCall("product_lookup");
    return (e.inject(rule!, occurrence, price).payload as any).price;
  };
  assert.equal(run(123), run(123));
  const values = new Set(Array.from({ length: 20 }, (_, i) => run(i)));
  assert.ok(values.size > 10);
});

test("stale ages the timestamp and changes the value", () => {
  const e = engineWith([{ tool: "web_search", fault_type: "stale" }], 3);
  const { rule, occurrence } = e.nextCall("web_search");
  const out = e.inject(rule!, occurrence, web);
  const p = out.payload as any;
  assert.notEqual(p.results[0].snippet, web.results[0].snippet);
  assert.ok(p.results[0].published < "2026-01-01", p.results[0].published);
  assert.match(p.results[0].published, /^\d{4}-\d{2}-\d{2}$/);
});

test("malformed breaks the schema", () => {
  const seen = new Set<string>();
  for (let seed = 0; seed < 30; seed++) {
    const e = engineWith([{ tool: "inventory_query", fault_type: "malformed" }], seed);
    const { rule, occurrence } = e.nextCall("inventory_query");
    const out = e.inject(rule!, occurrence, inv);
    const p = out.payload as any;
    seen.add(out.detail.malformation as string);
    assert.ok(p.stock === "unknown" || !("stock" in p));
  }
  assert.deepEqual([...seen].sort(), ["drop_field", "string_value"]);
});

test("timeout delays without changing the payload", () => {
  const e = engineWith([{ tool: "inventory_query", fault_type: "timeout", delay_ms: 50 }]);
  const { rule, occurrence } = e.nextCall("inventory_query");
  const out = e.inject(rule!, occurrence, inv);
  assert.equal(out.delay_ms, 50);
  assert.deepEqual(out.payload, inv);
});

test("regression: injected payload stays inside a valid MCP envelope", () => {
  const envelope = { content: [{ type: "text", text: JSON.stringify(inv) }], isError: false };
  const ex = extractPayload(envelope)!;
  const e = engineWith([{ tool: "inventory_query", fault_type: "silent_wrong", mutation: { set: { stock: 20 } } }]);
  const { rule, occurrence } = e.nextCall("inventory_query");
  const wrapped = rewrapPayload(envelope, ex.textIndex, e.inject(rule!, occurrence, ex.payload).payload);
  assert.equal(wrapped.isError, false);
  assert.equal(wrapped.content.length, 1);
  assert.equal(wrapped.content[0].type, "text");
  assert.equal(JSON.parse(wrapped.content[0].text).stock, 20);
  assert.equal(JSON.parse(envelope.content[0].text).stock, 0, "original envelope untouched");
});
