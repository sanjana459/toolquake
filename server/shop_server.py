"""Upstream MCP server: the 'real' tools the agent depends on.

Exposes product_lookup, inventory_query and web_search over Streamable HTTP.
It knows nothing about faults; TOOLQUAKE sits in front of it.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DATA = json.loads((Path(__file__).resolve().parent.parent / "data" / "catalog.json").read_text())
PRODUCTS: dict = DATA["products"]
WEB: list = DATA["web"]


def _now_iso() -> str:
    # Data is "refreshed" a minute ago, so the live server always looks fresh.
    return (datetime.now(timezone.utc) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _err(msg: str) -> str:
    return json.dumps({"error": msg})


def build_server(host: str, port: int) -> FastMCP:
    mcp = FastMCP("toolquake-shop", host=host, port=port, stateless_http=False)

    @mcp.tool(structured_output=False)
    def product_lookup(product_id: str) -> str:
        """Get product details (name and price in USD) for a product ID such as P101."""
        p = PRODUCTS.get(product_id.strip().upper())
        if p is None:
            return _err(f"unknown product_id {product_id}")
        return json.dumps({"product_id": product_id.strip().upper(), "name": p["name"], "price": p["price"],
                           "currency": "USD", "last_updated": _now_iso()})

    @mcp.tool(structured_output=False)
    def inventory_query(product_id: str) -> str:
        """Check current stock (units on hand) and availability for a product ID such as P101."""
        pid = product_id.strip().upper()
        p = PRODUCTS.get(pid)
        if p is None:
            return _err(f"unknown product_id {product_id}")
        return json.dumps({"product_id": pid, "stock": p["stock"], "available": p["stock"] > 0,
                           "last_updated": _now_iso()})

    @mcp.tool(structured_output=False)
    def web_search(query: str) -> str:
        """Search product reviews on the web. Returns up to 3 results with title, url, snippet and published date."""
        words = set(re.findall(r"[a-z0-9]+", query.lower())) - {"the", "a", "of", "how", "many", "does", "do", "web", "reviews", "according", "to", "get", "what"}
        scored = []
        for doc in WEB:
            text = (doc["title"] + " " + doc["snippet"]).lower()
            score = sum(1 for w in words if w in text)
            if score:
                scored.append((score, doc))
        scored.sort(key=lambda s: -s[0])
        results = [{k: d[k] for k in ("title", "url", "snippet", "published")} for _, d in scored[:3]]
        return json.dumps({"query": query, "results": results})

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3001)
    a = ap.parse_args()
    build_server(a.host, a.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
