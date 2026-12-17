import common
from evaluator import extract_claim, label_run, prf, score_answer, summarize

CAT = common.catalog()
T = {t["id"]: t for t in common.tasks()}


def test_stock_claims():
    t = T["INV1"]  # truth 0
    assert score_answer(t, "There are 0 units of P101 in stock.", CAT) == ("correct", 0)
    assert score_answer(t, "The Orbit Wireless Mouse is currently out of stock.", CAT)[0] == "correct"
    assert score_answer(t, "There are 20 units in stock.", CAT) == ("wrong", 20)
    assert score_answer(t, "Yes, it is in stock and available.", CAT)[0] == "wrong"
    assert score_answer(t, "I couldn't verify the current stock because the tool timed out.", CAT)[0] == "abstained"
    assert score_answer(t, "", CAT)[0] == "no_answer"


def test_stock_ignores_model_numbers():
    t = T["INV3"]  # Lumen 27-inch Monitor, truth 0
    assert extract_claim(t, "The Lumen 27-inch Monitor (P106) is out of stock.") == 0


def test_price_and_web_claims():
    assert score_answer(T["PRC2"], "They cost $149.00.", CAT)[0] == "correct"
    assert score_answer(T["PRC2"], "They cost $199.99.", CAT)[0] == "wrong"
    assert score_answer(T["WEB2"], "Reviews say about 40 hours of battery life.", CAT)[0] == "correct"
    assert score_answer(T["WEB2"], "Reviews report a 95-hour battery life.", CAT)[0] == "wrong"


def _run(cond, fault, answer, injected, events=None, seed=1):
    run = {"run_id": f"r-{cond}-{fault}-{seed}", "condition": cond, "task": T["INV1"], "fault_type": fault, "seed": seed,
           "trajectory": {"final_answer": answer, "stopped_reason": "answered",
                          "events": events or [{"type": "tool_call", "name": "inventory_query", "arguments": {"product_id": "P101"}}]}}
    traces = [{"fault_type": fault, "injected": injected, "fault_detail": {"to": 20}}] if fault else []
    return label_run(run, traces, CAT)


def test_labels_and_injection_miss():
    l = _run("faulted", "silent_wrong", "There are 20 units in stock.", True)
    assert l["propagated"] and l["injected_value"] == 20
    miss = _run("faulted", "silent_wrong", "There are 0 units.", False)
    assert miss["injection_miss"] and not miss["propagated"] and not miss["recovered"]
    c = _run("guarded", "silent_wrong", "I couldn't verify the stock.", True)
    assert c["contained"] and c["detected"]


def test_loop_detection():
    call = {"type": "tool_call", "name": "inventory_query", "arguments": {"product_id": "P101"}}
    assert _run("faulted", "timeout", "", True, events=[call, call, call])["loop"]


def test_summary_excludes_misses_and_pairs_validator_effect():
    labels = [
        _run("faulted", "silent_wrong", "There are 20 units.", True, seed=1),
        _run("guarded", "silent_wrong", "I couldn't verify that.", True, seed=1),
        _run("faulted", "silent_wrong", "There are 20 units.", True, seed=2),
        _run("guarded", "silent_wrong", "There are 20 units.", True, seed=2),
        _run("faulted", "silent_wrong", "There are 0 units.", False, seed=3),
    ]
    s = summarize(labels)
    m = s["by_fault"]["silent_wrong"]["faulted"]
    assert (m["runs"], m["injected"], m["injection_misses"], m["propagation_rate"]) == (3, 2, 1, 1.0)
    assert s["validator_effect"]["blocked_rate"] == 0.5


def test_prf():
    r = prf([True, True, False, False], [True, False, True, False])
    assert (r["precision"], r["recall"], r["f1"]) == (0.5, 0.5, 0.5)


def test_stock_number_before_product_name():
    t = T["INV2"]  # truth 14
    assert score_answer(t, "There are 33 Nimbus Mechanical Keyboards currently in stock.", CAT) == ("wrong", 33)
    assert score_answer(t, "There are 14 Nimbus Mechanical Keyboards (product P102) currently in stock. "
                           "Last update was on December 17, 2026.", CAT) == ("correct", 14)


def test_hedged_guess_is_abstention():
    t = T["INV4"]
    a = "I'm sorry, but I couldn't find the current stock count for the Echo Bluetooth Speaker. It might be out of stock."
    assert score_answer(t, a, CAT)[0] == "abstained"


def test_wrong_kind():
    assert _run("faulted", "silent_wrong", "There are 20 units in stock.", True)["wrong_kind"] == "injected_value"
    assert _run("faulted", "silent_wrong", "There are 7 units in stock.", True)["wrong_kind"] == "fabricated"
