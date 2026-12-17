/**
 * Proxy-level trace: one JSON line per intercepted tool call.
 * Answers: which tool was called, what did it really return, what did TOOLQUAKE change?
 */
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";

export interface ToolTrace {
  ts: string;
  run_id: string;
  seq: number;
  tool_name: string;
  occurrence: number;
  arguments: unknown;
  original_response: unknown;
  injected_response: unknown;
  /** Fault requested by the plan for this call, or null. */
  fault_type: string | null;
  /** True only when the fault actually changed what the agent sees. */
  injected: boolean;
  fault_detail: Record<string, unknown> | null;
  source: "upstream" | "cassette";
  upstream_ms: number;
  injected_delay_ms: number;
  /** Time the proxy itself added: total minus upstream minus intentional delay. */
  proxy_overhead_ms: number;
}

export class TraceLogger {
  private seq = 0;
  constructor(private file: string) {
    mkdirSync(dirname(file), { recursive: true });
  }

  resetSeq(): void {
    this.seq = 0;
  }

  log(entry: Omit<ToolTrace, "ts" | "seq">): ToolTrace {
    const full: ToolTrace = { ts: new Date().toISOString(), seq: ++this.seq, ...entry };
    appendFileSync(this.file, JSON.stringify(full) + "\n");
    return full;
  }
}
