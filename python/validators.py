"""Validation at the tool-response boundary: runs BEFORE the model sees a tool result.

Two layers:
  schema   - Pydantic: required fields and types. Catches malformed payloads.
             Cannot tell whether a well-formed value is true.
  semantic - does the value make sense?
               1. logical consistency (stock >= 0, available == stock > 0, price > 0)
               2. freshness (timestamp within an allowed age, not in the future)
               3. trusted-source comparison against data/trusted_reference.json
                  (partial coverage on purpose; uncovered items can't be cross-checked)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

import common


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")


class InventoryResponse(_Strict):
    product_id: str
    stock: int
    available: bool
    last_updated: str


class ProductResponse(_Strict):
    product_id: str
    name: str
    price: float
    currency: str
    last_updated: str


class WebResult(_Strict):
    title: str
    url: str
    snippet: str
    published: str


class WebSearchResponse(_Strict):
    query: str
    results: list[WebResult]


SCHEMAS: dict[str, type[BaseModel]] = {
    "inventory_query": InventoryResponse,
    "product_lookup": ProductResponse,
    "web_search": WebSearchResponse,
}


@dataclass
class ValidationReport:
    ok: bool
    layer: str | None = None          # "schema" | "semantic" | None
    checks: list[str] = field(default_factory=list)   # which checks ran
    reasons: list[str] = field(default_factory=list)  # why it failed (may contain trusted values)
    failed_checks: list[str] = field(default_factory=list)  # names only, safe to show the model

    def as_dict(self) -> dict:
        return {"ok": self.ok, "layer": self.layer, "checks": self.checks, "reasons": self.reasons,
                "failed_checks": self.failed_checks}


@dataclass
class ValidatorConfig:
    max_age_record: timedelta = timedelta(minutes=10)   # inventory / product data
    max_age_web: timedelta = timedelta(days=365)        # review articles
    clock_skew: timedelta = timedelta(minutes=2)
    trusted: dict | None = None


def _parse_ts(s: str) -> datetime:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def check_freshness(ts: str, max_age: timedelta, now: datetime, skew: timedelta) -> str | None:
    try:
        t = _parse_ts(ts)
    except ValueError:
        return f"unparseable timestamp {ts!r}"
    age = now - t
    if age < -skew:
        return f"timestamp {ts} is in the future"
    if age > max_age:
        return f"data is {age.days}d {age.seconds // 3600}h old (max {max_age})"
    return None


def check_consistency(tool: str, data: dict) -> list[str]:
    problems = []
    if tool == "inventory_query":
        if data["stock"] < 0:
            problems.append("negative stock")
        if data["available"] != (data["stock"] > 0):
            problems.append(f"available={data['available']} contradicts stock={data['stock']}")
    elif tool == "product_lookup":
        if data["price"] <= 0:
            problems.append("non-positive price")
    return problems


def check_trusted(tool: str, data: dict, trusted: dict) -> tuple[bool, list[str]]:
    """Returns (covered, problems). covered=False means no trusted data exists to compare with."""
    if tool in ("inventory_query", "product_lookup"):
        ref = trusted.get("products", {}).get(data["product_id"])
        if ref is None:
            return False, []
        key = "stock" if tool == "inventory_query" else "price"
        if abs(float(data[key]) - float(ref[key])) > 0.005:
            return True, [f"{key}={data[key]} disagrees with trusted source ({ref[key]})"]
        return True, []
    if tool == "web_search":
        covered, problems = False, []
        for r in data["results"]:
            facts = trusted.get("web_facts", {}).get(r["url"])
            if facts is None:
                continue
            covered = True
            nums = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", r["snippet"])}
            for f in facts:
                if float(f) not in nums:
                    problems.append(f"{r['url']}: snippet no longer states trusted value {f}")
        return covered, problems
    return False, []


def validate(tool: str, raw_text: str, cfg: ValidatorConfig | None = None, now: datetime | None = None) -> ValidationReport:
    cfg = cfg or ValidatorConfig()
    trusted = cfg.trusted if cfg.trusted is not None else common.trusted_reference()
    now = now or datetime.now(timezone.utc)
    rep = ValidationReport(ok=True)

    # --- schema layer
    rep.checks.append("schema")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return ValidationReport(False, "schema", rep.checks, ["response is not valid JSON"], ["schema"])
    if isinstance(data, dict) and "error" in data and len(data) == 1:
        return rep  # a genuine upstream error message, not a corrupted payload
    schema = SCHEMAS.get(tool)
    if schema is None:
        return rep
    try:
        schema.model_validate(data)
    except ValidationError as e:
        reasons = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        return ValidationReport(False, "schema", rep.checks, reasons, ["schema"])

    # --- semantic layer
    problems: list[str] = []
    failed: list[str] = []
    rep.checks.append("consistency")
    c = check_consistency(tool, data)
    problems += c
    failed += ["consistency"] if c else []

    rep.checks.append("freshness")
    n_before = len(problems)
    if tool == "web_search":
        for r in data["results"]:
            p = check_freshness(r["published"], cfg.max_age_web, now, cfg.clock_skew)
            if p:
                problems.append(f"{r['url']}: {p}")
    else:
        p = check_freshness(data["last_updated"], cfg.max_age_record, now, cfg.clock_skew)
        if p:
            problems.append(p)

    failed += ["freshness"] if len(problems) > n_before else []
    covered, tp = check_trusted(tool, data, trusted)
    if covered:
        rep.checks.append("trusted_source")
    problems += tp
    failed += ["trusted-source"] if tp else []

    if problems:
        return ValidationReport(False, "semantic", rep.checks, problems, failed)
    return rep
