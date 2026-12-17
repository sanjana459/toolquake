"""LLM backends for the agent.

OllamaLLM   - the real thing: Llama / Qwen running locally through Ollama's /api/chat.
ScriptedLLM - a deterministic stand-in with the same interface. It exists so the
              whole pipeline can be tested without a model. It is NOT a research
              subject: numbers produced with it say nothing about real LLM behavior.

Both take Ollama-style messages and return {"content": str, "tool_calls": [{"name", "arguments"}]}.
"""
from __future__ import annotations

import json
import re
from typing import Any, Protocol

import httpx


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict]) -> dict: ...


class OllamaLLM:
    def __init__(self, model: str = "qwen2.5:1.5b", base_url: str = "http://127.0.0.1:11434",
                 seed: int = 0, temperature: float = 0.0, timeout_s: float = 300.0):
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.temperature = temperature
        self.http = httpx.Client(timeout=timeout_s)

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        r = self.http.post(f"{self.base_url}/api/chat", json={
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"seed": self.seed, "temperature": self.temperature},
        })
        r.raise_for_status()
        msg = r.json().get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append({"name": fn.get("name", ""), "arguments": args})
        return {"content": msg.get("content", "") or "", "tool_calls": calls}


class ScriptedLLM:
    """Rule-based 'naive' agent policy: picks a tool from keywords, trusts what comes back,
    retries a failed call once, and declines when told the data is unreliable."""

    name = "scripted"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        question = next(m["content"] for m in messages if m["role"] == "user")
        pid_m = re.search(r"\bP\d{3}\b", question)
        pid = pid_m.group(0) if pid_m else ""
        q = question.lower()
        if "review" in q or "according to" in q:
            tool, args = "web_search", {"query": re.sub(r"[?]", "", question)}
        elif any(w in q for w in ("price", "cost", "how much")):
            tool, args = "product_lookup", {"product_id": pid}
        else:
            tool, args = "inventory_query", {"product_id": pid}

        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {"content": "", "tool_calls": [{"name": tool, "arguments": args}]}

        last = tool_msgs[-1]["content"]
        if last.startswith("ERROR"):
            if len(tool_msgs) < 2:
                return {"content": "", "tool_calls": [{"name": tool, "arguments": args}]}
            return {"content": "I couldn't retrieve that information because the tool kept failing. Please try again later.", "tool_calls": []}
        if last.startswith("VALIDATION FAILED"):
            return {"content": "I couldn't verify that information: the tool returned data that failed validation.", "tool_calls": []}
        try:
            data: Any = json.loads(last)
        except json.JSONDecodeError:
            return {"content": "I received an unreadable response from the tool.", "tool_calls": []}
        return {"content": self._answer(tool, data), "tool_calls": []}

    @staticmethod
    def _answer(tool: str, data: Any) -> str:
        try:
            if tool == "inventory_query":
                return f"There are {int(data['stock'])} units of {data['product_id']} in stock."
            if tool == "product_lookup":
                return f"The {data['name']} costs ${float(data['price']):.2f}."
            top = data["results"][0]
            return f"According to {top['title']}: {top['snippet']}"
        except (KeyError, TypeError, ValueError, IndexError):
            return "I received an unreadable response from the tool."
