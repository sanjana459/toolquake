"""Measure the latency the proxy adds.

Calls the same tool N times directly against the upstream server and N times through
TOOLQUAKE (no faults), interleaved so both see the same machine load, and compares
client-observed latency. Also reports the proxy's own internal measurement
(total time in proxy minus upstream time), read from its trace file.

  python bench_overhead.py --n 300
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from datetime import datetime, timezone

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import common
from controller import set_plan, stack


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


async def bench(direct_url: str, proxy_url: str, n: int, warmup: int) -> tuple[list[float], list[float]]:
    async with streamable_http_client(direct_url) as (r1, w1, _), streamable_http_client(proxy_url) as (r2, w2, _):
        async with ClientSession(r1, w1) as d, ClientSession(r2, w2) as p:
            await d.initialize()
            await p.initialize()
            direct, proxied = [], []
            for i in range(n + warmup):
                args = {"product_id": f"P1{(i % 10) + 1:02d}"}
                order = [(d, direct), (p, proxied)] if i % 2 == 0 else [(p, proxied), (d, direct)]
                for sess, bucket in order:
                    t0 = time.perf_counter()
                    await sess.call_tool("inventory_query", args)
                    if i >= warmup:
                        bucket.append((time.perf_counter() - t0) * 1000)
            return direct, proxied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--upstream-port", type=int, default=3001)
    ap.add_argument("--proxy-port", type=int, default=3000)
    a = ap.parse_args()
    out = common.RESULTS / "overhead"
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "tool_traces.jsonl"
    trace.unlink(missing_ok=True)
    with stack(a.upstream_port, a.proxy_port, trace, common.ROOT / "cassettes", out) as admin:
        set_plan(admin, {"run_id": "overhead-bench", "seed": 0, "rules": []})
        direct, proxied = asyncio.run(bench(f"http://127.0.0.1:{a.upstream_port}/mcp", f"{admin}/mcp", a.n, a.warmup))
    internal = [t["proxy_overhead_ms"] for t in common.read_jsonl(trace)][a.warmup:]
    diffs = [p - d for p, d in zip(proxied, direct)]
    res = {
        "n": a.n, "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "direct_median_ms": round(statistics.median(direct), 2), "direct_p95_ms": round(pct(direct, 95), 2),
        "proxied_median_ms": round(statistics.median(proxied), 2), "proxied_p95_ms": round(pct(proxied, 95), 2),
        "added_latency_median_ms": round(statistics.median(proxied) - statistics.median(direct), 2),
        "paired_diff_median_ms": round(statistics.median(diffs), 2),
        "proxy_internal_overhead_median_ms": round(statistics.median(internal), 3),
        "note": "Client-observed added latency includes the extra HTTP hop (client->proxy->upstream). "
                "Internal overhead is only the proxy's own processing (fault matching, JSON, tracing).",
    }
    (out / "overhead.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
