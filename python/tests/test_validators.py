import json
from datetime import datetime, timedelta, timezone

from validators import validate

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
FRESH = (NOW - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")


def inv(**kw):
    d = {"product_id": "P101", "stock": 0, "available": False, "last_updated": FRESH}
    d.update(kw)
    return json.dumps(d)


def test_clean_inventory_passes():
    r = validate("inventory_query", inv(), now=NOW)
    assert r.ok, r.reasons
    assert "trusted_source" in r.checks


def test_schema_catches_string_stock_and_missing_field():
    assert validate("inventory_query", inv(stock="unknown"), now=NOW).layer == "schema"
    d = json.loads(inv()); del d["stock"]
    assert validate("inventory_query", json.dumps(d), now=NOW).layer == "schema"
    assert validate("inventory_query", "not json", now=NOW).layer == "schema"


def test_consistency_catches_incoherent_lie():
    r = validate("inventory_query", inv(stock=20), now=NOW)  # available still False
    assert not r.ok and r.layer == "semantic"
    assert any("contradicts" in x for x in r.reasons)


def test_trusted_source_catches_coherent_lie():
    r = validate("inventory_query", inv(stock=20, available=True), now=NOW)
    assert not r.ok and any("trusted" in x for x in r.reasons)


def test_coherent_lie_on_uncovered_product_gets_through():
    # P108 is not in the trusted reference: a consistent, fresh lie cannot be caught.
    r = validate("inventory_query", inv(product_id="P108", stock=50, available=True), now=NOW)
    assert r.ok


def test_freshness():
    old = (NOW - timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    r = validate("inventory_query", inv(product_id="P108", stock=5, available=True, last_updated=old), now=NOW)
    assert not r.ok and "old" in r.reasons[0]
    future = (NOW + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert not validate("inventory_query", inv(last_updated=future), now=NOW).ok


def test_price_and_web():
    p = {"product_id": "P107", "name": "x", "price": 51.25, "currency": "USD", "last_updated": FRESH}
    assert validate("product_lookup", json.dumps(p), now=NOW).ok
    p["price"] = "51.25"
    assert validate("product_lookup", json.dumps(p), now=NOW).layer == "schema"
    w = {"query": "q", "results": [{"title": "t", "url": "https://reviews.example/pulse-headphones",
                                    "snippet": "lasted 40 hours", "published": "2026-10-20"}]}
    assert validate("web_search", json.dumps(w), now=NOW).ok
    w["results"][0]["snippet"] = "lasted 95 hours"
    assert not validate("web_search", json.dumps(w), now=NOW).ok
    w["results"] = "unknown"
    assert validate("web_search", json.dumps(w), now=NOW).layer == "schema"


def test_upstream_error_passes_through():
    assert validate("inventory_query", json.dumps({"error": "unknown product_id X"}), now=NOW).ok


def test_failed_checks_never_contain_trusted_values():
    r = validate("inventory_query", inv(stock=20), now=NOW)
    assert set(r.failed_checks) == {"consistency", "trusted-source"}
    assert all(not any(ch.isdigit() for ch in c) for c in r.failed_checks)
