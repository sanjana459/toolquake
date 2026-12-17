/**
 * TOOLQUAKE proxy.
 *
 *   Python agent (MCP client) --HTTP--> TOOLQUAKE :3000/mcp --HTTP--> upstream MCP server :3001/mcp
 *
 * To the agent it looks like an ordinary MCP server. Tool discovery is forwarded
 * unchanged; tool calls are forwarded, the response is intercepted, and the fault
 * engine may corrupt or delay it before it goes back.
 *
 * Admin endpoints (used by python/controller.py):
 *   POST /admin/plan   set the fault plan for the next run (also resets call counters)
 *   POST /admin/reset  clear the plan (pure pass-through)
 *   GET  /health       liveness + current plan
 */
import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer, IncomingMessage, ServerResponse } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { CallToolRequestSchema, isInitializeRequest, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";

import { extractPayload, FaultConfig, FaultEngine, FaultPlan, rewrapPayload } from "./fault_engine.js";
import { TraceLogger } from "./trace_logger.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");

function arg(name: string, envName: string, dflt: string): string {
  const i = process.argv.indexOf(`--${name}`);
  if (i >= 0 && process.argv[i + 1]) return process.argv[i + 1];
  return process.env[envName] ?? dflt;
}

const PORT = Number(arg("port", "TOOLQUAKE_PORT", "3000"));
const UPSTREAM_URL = arg("upstream", "TOOLQUAKE_UPSTREAM", "http://127.0.0.1:3001/mcp");
const TRACE_FILE = arg("trace-file", "TOOLQUAKE_TRACE_FILE", join(ROOT, "logs", "tool_traces.jsonl"));
const FAULT_CONFIG = arg("fault-config", "TOOLQUAKE_FAULT_CONFIG", join(ROOT, "configs", "fault_config.json"));
const CASSETTE_DIR = arg("cassette-dir", "TOOLQUAKE_CASSETTE_DIR", join(ROOT, "cassettes"));

const engine = new FaultEngine(JSON.parse(readFileSync(FAULT_CONFIG, "utf8")) as FaultConfig);
const tracer = new TraceLogger(TRACE_FILE);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const stableStringify = (v: unknown): string =>
  v && typeof v === "object" && !Array.isArray(v)
    ? `{${Object.keys(v as object).sort().map((k) => `${JSON.stringify(k)}:${stableStringify((v as any)[k])}`).join(",")}}`
    : JSON.stringify(v);

// ------------------------------------------------------------- record / replay

/** A cassette stores raw upstream responses so a run can be replayed without the live server. */
let cassette: Record<string, unknown> = {};
let cassettePath: string | null = null;
const exactCallCounts = new Map<string, number>();

function cassetteKey(tool: string, args: unknown): string {
  const base = `${tool}|${stableStringify(args ?? {})}`;
  const n = (exactCallCounts.get(base) ?? 0) + 1;
  exactCallCounts.set(base, n);
  return `${base}|${n}`;
}

// ------------------------------------------------------------- upstream

let upstream: Client | null = null;

async function getUpstream(): Promise<Client> {
  if (upstream) return upstream;
  const c = new Client({ name: "toolquake-proxy", version: "1.0.0" });
  await c.connect(new StreamableHTTPClientTransport(new URL(UPSTREAM_URL)));
  upstream = c;
  c.onclose = () => {
    upstream = null;
  };
  return c;
}

// ------------------------------------------------------------- tool call path

async function handleToolCall(name: string, args: Record<string, unknown> | undefined): Promise<any> {
  const t0 = performance.now();
  const plan = engine.getPlan();
  const mode = plan?.mode ?? "live";
  const { occurrence, rule } = engine.nextCall(name);
  const key = cassetteKey(name, args);

  // 1. Get the real response (from upstream or from the recorded cassette).
  let original: any;
  let upstreamMs = 0;
  let source: "upstream" | "cassette" = "upstream";
  if (mode === "replay") {
    if (!(key in cassette)) throw new Error(`replay: no recorded response for ${key}`);
    original = cassette[key];
    source = "cassette";
  } else {
    const u0 = performance.now();
    original = await (await getUpstream()).callTool({ name, arguments: args ?? {} });
    upstreamMs = performance.now() - u0;
    if (mode === "record" && cassettePath) {
      cassette[key] = original;
      writeFileSync(cassettePath, JSON.stringify(cassette, null, 1));
    }
  }

  // 2. Apply the fault, if this call is the one the plan targets.
  let result = original;
  let injected = false;
  let delayMs = 0;
  let detail: Record<string, unknown> | null = null;
  if (rule) {
    const extracted = extractPayload(original);
    if (extracted) {
      const outcome = engine.inject(rule, occurrence, extracted.payload);
      injected = outcome.applied;
      delayMs = outcome.delay_ms;
      detail = outcome.detail;
      result = rewrapPayload(original, extracted.textIndex, outcome.payload);
    } else {
      detail = { fault_type: rule.fault_type, reason: "response was not JSON text; not injected" };
    }
  }
  const overheadMs = performance.now() - t0 - upstreamMs;

  tracer.log({
    run_id: plan?.run_id ?? "none",
    tool_name: name,
    occurrence,
    arguments: args ?? {},
    original_response: extractPayload(original)?.payload ?? original,
    injected_response: extractPayload(result)?.payload ?? result,
    fault_type: rule?.fault_type ?? null,
    injected,
    fault_detail: detail,
    source,
    upstream_ms: round(upstreamMs),
    injected_delay_ms: delayMs,
    proxy_overhead_ms: round(overheadMs),
  });

  // 3. Timeout fault: hold the response past the client's deadline.
  if (delayMs > 0) await sleep(delayMs);
  return result;
}

const round = (x: number) => Math.round(x * 1000) / 1000;

// ------------------------------------------------------------- MCP server side

function newMcpServer(): Server {
  const server = new Server({ name: "toolquake", version: "1.0.0" }, { capabilities: { tools: {} } });
  server.setRequestHandler(ListToolsRequestSchema, async () => (await getUpstream()).listTools());
  server.setRequestHandler(CallToolRequestSchema, async (req) => handleToolCall(req.params.name, req.params.arguments));
  return server;
}

const transports = new Map<string, StreamableHTTPServerTransport>();

async function readJson(req: IncomingMessage): Promise<any> {
  const chunks: Buffer[] = [];
  for await (const c of req) chunks.push(c as Buffer);
  const raw = Buffer.concat(chunks).toString("utf8");
  return raw ? JSON.parse(raw) : undefined;
}

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(body));
}

async function handleMcp(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const sid = req.headers["mcp-session-id"] as string | undefined;
  const body = req.method === "POST" ? await readJson(req) : undefined;

  let transport = sid ? transports.get(sid) : undefined;
  if (!transport) {
    if (req.method !== "POST" || !isInitializeRequest(body)) {
      return sendJson(res, 400, { jsonrpc: "2.0", error: { code: -32000, message: "No valid session" }, id: null });
    }
    const t = new StreamableHTTPServerTransport({
      sessionIdGenerator: () => randomUUID(),
      onsessioninitialized: (id) => void transports.set(id, t),
    });
    t.onclose = () => {
      if (t.sessionId) transports.delete(t.sessionId);
    };
    await newMcpServer().connect(t);
    transport = t;
  }
  await transport.handleRequest(req, res, body);
}

async function handleAdmin(req: IncomingMessage, res: ServerResponse, path: string): Promise<void> {
  if (path === "/health") {
    let upstreamOk = true;
    try {
      await getUpstream();
    } catch {
      upstreamOk = false;
    }
    return sendJson(res, 200, { ok: true, upstream: UPSTREAM_URL, upstream_connected: upstreamOk, plan: engine.getPlan() });
  }
  if (path === "/admin/reset" && req.method === "POST") {
    engine.setPlan(null);
    exactCallCounts.clear();
    return sendJson(res, 200, { ok: true });
  }
  if (path === "/admin/plan" && req.method === "POST") {
    const plan = (await readJson(req)) as FaultPlan;
    if (!plan?.run_id || !Array.isArray(plan.rules)) return sendJson(res, 400, { error: "plan needs run_id and rules[]" });
    engine.setPlan(plan);
    exactCallCounts.clear();
    tracer.resetSeq();
    cassette = {};
    cassettePath = null;
    if (plan.mode === "record" || plan.mode === "replay") {
      if (!plan.cassette) return sendJson(res, 400, { error: "record/replay needs a cassette name" });
      mkdirSync(CASSETTE_DIR, { recursive: true });
      cassettePath = join(CASSETTE_DIR, `${plan.cassette.replace(/[^\w.-]/g, "_")}.json`);
      // Create the cassette up front: a run where the agent makes no tool call must still be replayable.
      if (plan.mode === "record") writeFileSync(cassettePath, "{}");
      if (plan.mode === "replay") {
        if (!existsSync(cassettePath)) return sendJson(res, 404, { error: `no cassette ${cassettePath}` });
        cassette = JSON.parse(readFileSync(cassettePath, "utf8"));
      }
    }
    return sendJson(res, 200, { ok: true, run_id: plan.run_id, mode: plan.mode ?? "live" });
  }
  sendJson(res, 404, { error: "not found" });
}

const http = createServer(async (req, res) => {
  const path = new URL(req.url ?? "/", "http://x").pathname;
  try {
    if (path === "/mcp") await handleMcp(req, res);
    else await handleAdmin(req, res, path);
  } catch (err) {
    console.error("[toolquake]", err);
    if (!res.headersSent) sendJson(res, 500, { error: String(err) });
  }
});

http.listen(PORT, "127.0.0.1", () => {
  console.log(`[toolquake] proxy on http://127.0.0.1:${PORT}/mcp -> ${UPSTREAM_URL}`);
  console.log(`[toolquake] traces -> ${TRACE_FILE}`);
});
