"""The LLM agent: Ollama (or the scripted stand-in) + an MCP client, in one Python process.

    question -> LLM picks a tool -> MCP client calls it through TOOLQUAKE -> (optional validation)
             -> result goes back to the LLM -> ... -> final answer

Everything the agent does is recorded as events in a trajectory (the agent-level trace).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import validators
from llm import LLM, OllamaLLM, ScriptedLLM

# Chosen by comparing four prompts on CLEAN runs only (no faults) with qwen2.5:1.5b:
# right-tool rate none 7/10, Qwen default 7/10, this one 9/10, a longer "always use tools" prompt 5/10.
SYSTEM_PROMPT = "You are a shopping assistant. Use the tools to answer questions about products."


@dataclass
class AgentConfig:
    mcp_url: str = "http://127.0.0.1:3000/mcp"
    tool_timeout_s: float = 2.5
    max_steps: int = 6
    validate: bool = False           # guarded condition: validate tool results before the LLM sees them
    max_retries: int = 0             # bounded retries (timeouts and schema failures only)
    backoff_s: float = 0.2           # exponential backoff base


def to_ollama_tools(mcp_tools: list[Any]) -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                               "parameters": t.inputSchema}} for t in mcp_tools]


async def _call_tool(session: ClientSession, name: str, args: dict, timeout_s: float) -> tuple[str, str]:
    """Returns (status, text). status in ok | timeout | error."""
    try:
        res = await session.call_tool(name, args, read_timeout_seconds=timedelta(seconds=timeout_s))
    except Exception as e:  # McpError on timeout, transport errors otherwise
        msg = str(e)
        if "timed out" in msg.lower() or "timeout" in msg.lower():
            return "timeout", f"ERROR: tool {name} timed out after {timeout_s}s"
        return "error", f"ERROR: tool {name} failed: {msg[:200]}"
    texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
    text = "\n".join(texts) if texts else json.dumps(res.model_dump(exclude_none=True))
    return ("error" if res.isError else "ok"), text


async def run_agent(question: str, llm: LLM, cfg: AgentConfig, run_id: str = "adhoc") -> dict:
    events: list[dict] = []
    t_start = time.perf_counter()
    final, stopped = "", "max_steps"

    async with streamable_http_client(cfg.mcp_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            allowed = {t.name for t in mcp_tools}
            tools = to_ollama_tools(mcp_tools)
            messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": question}]

            for step in range(cfg.max_steps):
                t0 = time.perf_counter()
                reply = await asyncio.to_thread(llm.chat, messages, tools)
                events.append({"type": "llm", "step": step, "content": reply["content"],
                               "tool_calls": reply["tool_calls"], "ms": round((time.perf_counter() - t0) * 1000, 1)})
                messages.append({"role": "assistant", "content": reply["content"],
                                 "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                                for c in reply["tool_calls"]]})
                if not reply["tool_calls"]:
                    final, stopped = reply["content"], "answered"
                    break

                for call in reply["tool_calls"]:
                    name, args = call["name"], call["arguments"] if isinstance(call["arguments"], dict) else {}
                    if name not in allowed:
                        # Never execute a tool the server didn't register.
                        shown = f"ERROR: unknown tool '{name}'. Available tools: {sorted(allowed)}"
                        events.append({"type": "tool_result", "name": name, "arguments": args, "status": "rejected",
                                       "raw": None, "validation": None, "shown": shown})
                        messages.append({"role": "tool", "tool_name": name, "content": shown})
                        continue

                    attempt = 0
                    while True:
                        events.append({"type": "tool_call", "name": name, "arguments": args, "attempt": attempt})
                        t0 = time.perf_counter()
                        status, text = await _call_tool(session, name, args, cfg.tool_timeout_s)
                        ms = round((time.perf_counter() - t0) * 1000, 1)
                        report = validators.validate(name, text) if (cfg.validate and status == "ok") else None
                        retryable = status == "timeout" or (report is not None and report.layer == "schema")
                        if retryable and attempt < cfg.max_retries:
                            events.append({"type": "tool_result", "name": name, "arguments": args, "status": status,
                                           "raw": text, "validation": report and report.as_dict(), "shown": None,
                                           "ms": ms, "retrying": True})
                            await asyncio.sleep(cfg.backoff_s * (2 ** attempt))
                            attempt += 1
                            continue
                        break

                    if report is not None and not report.ok:
                        # Full reasons stay in the trace; the model only learns WHICH check failed,
                        # never the trusted value (that would turn blocking into silent repair).
                        shown = ("VALIDATION FAILED: this tool result was blocked because it failed the "
                                 + ", ".join(report.failed_checks) + " check(s). Do not use it as fact.")
                    else:
                        shown = text
                    events.append({"type": "tool_result", "name": name, "arguments": args, "status": status,
                                   "raw": text, "validation": report and report.as_dict(), "shown": shown, "ms": ms})
                    messages.append({"role": "tool", "tool_name": name, "content": shown})

    return {"run_id": run_id, "question": question, "llm": llm.name, "final_answer": final,
            "stopped_reason": stopped, "steps": len([e for e in events if e["type"] == "llm"]),
            "events": events, "duration_ms": round((time.perf_counter() - t_start) * 1000, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the TOOLQUAKE agent one question.")
    ap.add_argument("question")
    ap.add_argument("--mcp-url", default="http://127.0.0.1:3000/mcp")
    ap.add_argument("--llm", choices=["scripted", "ollama"], default="scripted")
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    llm = OllamaLLM(a.model, seed=a.seed) if a.llm == "ollama" else ScriptedLLM(a.seed)
    out = asyncio.run(run_agent(a.question, llm, AgentConfig(mcp_url=a.mcp_url, validate=a.validate,
                                                              max_retries=2 if a.validate else 0)))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
