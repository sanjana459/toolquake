"""End-to-end: real upstream MCP server -> real TypeScript proxy -> Python MCP client agent."""
import asyncio
import json
from argparse import Namespace

import common
from agent import AgentConfig, run_agent
from controller import do_run, set_plan
from evaluator import label_run, score_answer

CAT = common.catalog()
T = {t["id"]: t for t in common.tasks()}
ARGS = Namespace(llm="scripted", tool_timeout=1.0, max_steps=6)


def traces_for(stack, run_id):
    return [t for t in common.read_jsonl(stack["dir"] / "tool_traces.jsonl") if t["run_id"] == run_id]


def test_clean_run_is_correct(live_stack):
    rec = do_run(live_stack["admin"], ARGS, "it", "clean", T["INV1"], None, 1)
    assert score_answer(T["INV1"], rec["trajectory"]["final_answer"], CAT)[0] == "correct"
    tr = traces_for(live_stack, rec["run_id"])
    assert len(tr) == 1 and tr[0]["injected"] is False and tr[0]["original_response"] == tr[0]["injected_response"]


def test_silent_wrong_propagates_without_validation(live_stack):
    rec = do_run(live_stack["admin"], ARGS, "it", "faulted", T["INV2"], "silent_wrong", 5)
    lab = label_run(rec, traces_for(live_stack, rec["run_id"]), CAT)
    assert lab["injected"] and lab["propagated"], rec["trajectory"]["final_answer"]


def test_guarded_blocks_silent_wrong_on_covered_product(live_stack):
    rec = do_run(live_stack["admin"], ARGS, "it", "guarded", T["INV2"], "silent_wrong", 5)
    lab = label_run(rec, traces_for(live_stack, rec["run_id"]), CAT)
    assert lab["injected"] and not lab["propagated"] and lab["validator_flagged"]


def test_timeout_then_bounded_retry_recovers(live_stack):
    rec = do_run(live_stack["admin"], ARGS, "it", "guarded", T["PRC1"], "timeout", 2)
    statuses = [e["status"] for e in rec["trajectory"]["events"] if e["type"] == "tool_result"]
    assert statuses[0] == "timeout" and statuses[-1] == "ok"
    assert label_run(rec, traces_for(live_stack, rec["run_id"]), CAT)["recovered"]


def test_malformed_reaches_client_as_valid_mcp(live_stack):
    # Regression: the corrupted payload must still arrive as a normal MCP text result.
    rec = do_run(live_stack["admin"], ARGS, "it", "faulted", T["WEB2"], "malformed", 3)
    res = [e for e in rec["trajectory"]["events"] if e["type"] == "tool_result"][0]
    assert res["status"] == "ok"
    json.loads(res["raw"])


def test_unknown_tool_is_rejected(live_stack):
    class Rogue:
        name = "rogue"
        def __init__(self): self.n = 0
        def chat(self, messages, tools):
            self.n += 1
            if self.n == 1:
                return {"content": "", "tool_calls": [{"name": "delete_database", "arguments": {}}]}
            return {"content": "done", "tool_calls": []}
    set_plan(live_stack["admin"], {"run_id": "rogue", "seed": 0, "rules": []})
    traj = asyncio.run(run_agent("hi", Rogue(), AgentConfig(mcp_url=live_stack["admin"] + "/mcp"), "rogue"))
    res = [e for e in traj["events"] if e["type"] == "tool_result"][0]
    assert res["status"] == "rejected" and traces_for(live_stack, "rogue") == []


def test_record_then_replay_is_identical(live_stack):
    a = do_run(live_stack["admin"], ARGS, "it", "faulted", T["PRC2"], "silent_wrong", 9, mode="record", cassette="it-prc2", run_id="rec")
    b = do_run(live_stack["admin"], ARGS, "it", "faulted", T["PRC2"], "silent_wrong", 9, mode="replay", cassette="it-prc2", run_id="rep")
    assert a["trajectory"]["final_answer"] == b["trajectory"]["final_answer"]
    assert traces_for(live_stack, "rep")[0]["source"] == "cassette"
    assert traces_for(live_stack, "rec")[0]["injected_response"] == traces_for(live_stack, "rep")[0]["injected_response"]


def test_blocked_message_does_not_leak_truth(live_stack):
    rec = do_run(live_stack["admin"], ARGS, "it", "guarded", T["INV1"], "silent_wrong", 5)
    shown = [e["shown"] for e in rec["trajectory"]["events"] if e["type"] == "tool_result"][-1]
    assert shown.startswith("VALIDATION FAILED") and "0" not in shown.replace("P101", "")
