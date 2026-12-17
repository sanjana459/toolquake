"""Experiment controller.

For every run it: picks (task, fault, seed, condition) -> builds a run ID -> tells the proxy which
tool call to corrupt -> runs the agent -> saves the trajectory. Then the evaluator scores everything.

Conditions:
  clean    no fault, no validation                        (baseline: does the agent work at all?)
  faulted  fault injected, no validation, no retries      (how often does the fault reach the answer?)
  guarded  same fault + schema/semantic validation + bounded retries with backoff

Usage:
  python controller.py run    --llm scripted --seeds 10
  python controller.py run    --llm ollama --model qwen2.5:1.5b --seeds 3
  python controller.py replay --llm ollama --model qwen2.5:1.5b --scenarios 20 --repeats 3
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

import common
import evaluator
from agent import AgentConfig, run_agent
from llm import OllamaLLM, ScriptedLLM

FAULTS = ["timeout", "stale", "malformed", "silent_wrong"]
CONDITIONS = ["clean", "faulted", "guarded"]


# ---------------------------------------------------------------- process management

@contextlib.contextmanager
def stack(upstream_port: int, proxy_port: int, trace_file: Path, cassette_dir: Path, log_dir: Path):
    """Start the upstream MCP server and the TOOLQUAKE proxy; stop them afterwards."""
    log_dir.mkdir(parents=True, exist_ok=True)
    up = subprocess.Popen([sys.executable, str(common.ROOT / "server" / "shop_server.py"), "--port", str(upstream_port)],
                          stdout=open(log_dir / "upstream.log", "w"), stderr=subprocess.STDOUT)
    tsx = common.ROOT / "proxy" / "node_modules" / ".bin" / "tsx"
    px = subprocess.Popen([str(tsx), "src/server.ts", "--port", str(proxy_port),
                           "--upstream", f"http://127.0.0.1:{upstream_port}/mcp",
                           "--trace-file", str(trace_file), "--cassette-dir", str(cassette_dir)],
                          cwd=common.ROOT / "proxy", stdout=open(log_dir / "proxy.log", "w"), stderr=subprocess.STDOUT)
    try:
        admin = f"http://127.0.0.1:{proxy_port}"
        deadline = time.time() + 30
        while True:
            try:
                if httpx.get(f"{admin}/health", timeout=2).json().get("upstream_connected"):
                    break
            except Exception:
                pass
            if time.time() > deadline or up.poll() is not None or px.poll() is not None:
                raise RuntimeError(f"stack failed to start; see {log_dir}/upstream.log and proxy.log")
            time.sleep(0.5)
        yield admin
    finally:
        for p in (px, up):
            p.terminate()
        for p in (px, up):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def set_plan(admin: str, plan: dict) -> None:
    r = httpx.post(f"{admin}/admin/plan", json=plan, timeout=10)
    r.raise_for_status()


# ---------------------------------------------------------------- one run

def make_llm(args, seed: int):
    if args.llm == "ollama":
        return OllamaLLM(args.model, base_url=args.ollama_url, seed=seed, temperature=args.temperature)
    return ScriptedLLM(seed)


def build_plan(run_id: str, task: dict, fault: str | None, seed: int, args, mode="live", cassette=None) -> dict:
    rules = []
    if fault:
        rule = {"tool": task["tool"], "occurrence": 1, "fault_type": fault}
        if fault == "timeout":
            rule["delay_ms"] = int(args.tool_timeout * 1000 * 1.6)
        rules.append(rule)
    plan = {"run_id": run_id, "seed": seed, "rules": rules, "mode": mode}
    if cassette:
        plan["cassette"] = cassette
    return plan


def agent_config(args, condition: str, mcp_url: str) -> AgentConfig:
    guarded = condition == "guarded"
    return AgentConfig(mcp_url=mcp_url, tool_timeout_s=args.tool_timeout, max_steps=args.max_steps,
                       validate=guarded, max_retries=2 if guarded else 0)


def do_run(admin: str, args, exp: str, condition: str, task: dict, fault: str | None, seed: int,
           mode="live", cassette=None, run_id: str | None = None) -> dict:
    run_id = run_id or f"{exp}-{condition}-{task['id']}-{fault or 'none'}-s{seed}"
    set_plan(admin, build_plan(run_id, task, fault, seed, args, mode, cassette))
    traj = asyncio.run(run_agent(task["question"], make_llm(args, seed), agent_config(args, condition, f"{admin}/mcp"), run_id))
    return {"run_id": run_id, "experiment": exp, "condition": condition, "task": task, "fault_type": fault,
            "seed": seed, "mode": mode, "trajectory": traj}


# ---------------------------------------------------------------- commands

def selected_tasks(args) -> list[dict]:
    ts = common.tasks()
    if args.tasks != "all":
        want = set(args.tasks.split(","))
        ts = [t for t in ts if t["id"] in want]
    return ts


def cmd_run(args) -> Path:
    exp = args.name or f"{args.llm}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out = common.RESULTS / exp
    out.mkdir(parents=True, exist_ok=True)
    faults = FAULTS if args.faults == "all" else args.faults.split(",")
    conditions = args.conditions.split(",")
    seeds = [args.base_seed + i for i in range(args.seeds)]
    tasks = selected_tasks(args)
    (out / "meta.json").write_text(json.dumps({
        "experiment": exp, "llm": args.llm if args.llm == "scripted" else f"ollama:{args.model}",
        "seeds": seeds, "faults": faults, "conditions": conditions, "tasks": [t["id"] for t in tasks],
        "tool_timeout_s": args.tool_timeout, "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2))

    plan = []
    for seed in seeds:
        for task in tasks:
            if "clean" in conditions:
                plan.append(("clean", task, None, seed))
            for fault in faults:
                for cond in ("faulted", "guarded"):
                    if cond in conditions:
                        plan.append((cond, task, fault, seed))

    done = {r["run_id"] for r in common.read_jsonl(out / "runs.jsonl")}  # resumable
    with stack(args.upstream_port, args.proxy_port, out / "tool_traces.jsonl", common.ROOT / "cassettes", out) as admin:
        t0 = time.time()
        for i, (cond, task, fault, seed) in enumerate(plan, 1):
            run_id = f"{exp}-{cond}-{task['id']}-{fault or 'none'}-s{seed}"
            if run_id in done:
                continue
            rec = do_run(admin, args, exp, cond, task, fault, seed, run_id=run_id)
            common.append_jsonl(out / "runs.jsonl", rec)
            if i % 10 == 0 or i == len(plan):
                print(f"[{i}/{len(plan)}] {time.time() - t0:.0f}s  last: {run_id} -> {rec['trajectory']['final_answer'][:70]!r}", flush=True)
    evaluator.cmd_report(out)
    print((out / "report.md").read_text())
    return out


def cmd_replay(args) -> Path:
    """Record each scenario once against the live server, then replay it N-1 times from the cassette
    with the same fault plan and the same seeds. If the agent is deterministic under fixed inputs,
    every replay should take the same actions and reach the same outcome."""
    exp = args.name or f"replay-{args.llm}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out = common.RESULTS / exp
    out.mkdir(parents=True, exist_ok=True)
    tasks = selected_tasks(args)
    faults = FAULTS if args.faults == "all" else args.faults.split(",")
    scenarios = [(t, f, args.base_seed + s) for s in range(args.seeds) for t in tasks for f in faults][: args.scenarios]
    (out / "meta.json").write_text(json.dumps({"experiment": exp, "llm": args.llm if args.llm == "scripted" else f"ollama:{args.model}",
                                               "scenarios": len(scenarios), "repeats": args.repeats}, indent=2))
    with stack(args.upstream_port, args.proxy_port, out / "tool_traces.jsonl", out / "cassettes", out) as admin:
        for i, (task, fault, seed) in enumerate(scenarios, 1):
            sid = f"{task['id']}-{fault}-s{seed}"
            for rep in range(args.repeats):
                mode = "record" if rep == 0 else "replay"
                rec = do_run(admin, args, exp, "faulted", task, fault, seed, mode=mode, cassette=sid,
                             run_id=f"{exp}-{sid}-r{rep}")
                rec.update(scenario_id=sid, repeat=rep)
                common.append_jsonl(out / "replay.jsonl", rec)
            print(f"[{i}/{len(scenarios)}] {sid}", flush=True)
    print(json.dumps(evaluator.cmd_replay(out), indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--name")
        p.add_argument("--llm", choices=["scripted", "ollama"], default="scripted")
        p.add_argument("--model", default="qwen2.5:1.5b")
        p.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--seeds", type=int, default=10)
        p.add_argument("--base-seed", type=int, default=1000)
        p.add_argument("--tasks", default="all")
        p.add_argument("--faults", default="all")
        p.add_argument("--tool-timeout", type=float, default=2.5)
        p.add_argument("--max-steps", type=int, default=6)
        p.add_argument("--upstream-port", type=int, default=3001)
        p.add_argument("--proxy-port", type=int, default=3000)
        if name == "run":
            p.add_argument("--conditions", default=",".join(CONDITIONS))
        else:
            p.add_argument("--scenarios", type=int, default=20)
            p.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_replay(a)


if __name__ == "__main__":
    main()
