"""Turns raw traces into labels and metrics.

Inputs (from one experiment directory):
  runs.jsonl         one record per agent run (task, condition, fault, seed, trajectory)
  tool_traces.jsonl  proxy-level trace (what the tool really returned, what we changed)

Per-run labels:
  injected     the planned fault actually changed a response the agent received
               (if the agent never called the target tool it's an injection MISS and is
               excluded from propagation rates)
  outcome      correct | wrong | abstained | no_claim | no_answer   (final answer vs ground truth)
  propagated   injected AND outcome == wrong  (the fault reached the final answer)
  contained    injected AND answer is safe but not correct (abstained / no_claim)
  recovered    injected AND outcome == correct
  detected     agent showed it noticed: retried, a validator flagged it, it switched tools, or it hedged
  loop         same tool+args called >= 3 times, or the step budget ran out

Sub-commands:
  report  <exp_dir>                 summary.json + report.md
  export  <exp_dir> --n 200         CSV of trajectories for MANUAL labeling (label columns left blank)
  f1      <exp_dir> --labels file   precision/recall/F1 of the automatic labels vs your manual ones
  replay  <exp_dir>                 replay equivalence from replay.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import common

ABSTAIN = re.compile(r"couldn'?t|could not|unable|can'?t|cannot|not able|timed out|time out|failed|"
                     r"unreliable|not verify|unverified|verify|don'?t have|do not have|no information|"
                     r"try again|not sure|uncertain|validation", re.I)
OUT_OF_STOCK = re.compile(r"out of stock|not in stock|sold out|no units|none in stock|not currently in stock|"
                          r"currently unavailable|not available|isn'?t available|no stock|zero", re.I)
IN_STOCK = re.compile(r"\bin stock\b|\bavailable\b", re.I)


HEDGE = re.compile(r"\b(might|may|possibly|perhaps|could be)\b", re.I)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def _clean(text: str) -> str:
    text = re.sub(rf"\b({MONTHS})\s+\d{{1,2}}(st|nd|rd|th)?(,\s*\d{{4}})?", " ", text)  # dates
    text = re.sub(r"\b(19|20)\d\d\b", " ", text)                    # years
    text = re.sub(r"\bP\d{3}\b", " ", text)                       # product ids
    text = re.sub(r"\b\d+[- ]?(inch|in\.|p)\b", " ", text, flags=re.I)  # 27-inch, 1080p
    return text


def extract_claim(task: dict, answer: str):
    """Pull the claimed value for the task's fact out of a free-text answer. None if no claim."""
    a = _clean(answer)
    if task["fact"] == "stock":
        # "33 units", "33 in stock", "33 Nimbus Mechanical Keyboards currently in stock"
        m = re.search(r"\b(\d+)\b(?:\s+[A-Za-z-]+){0,5}?\s+(?:units?|items?|pieces?|(?:currently\s+)?in stock|available|left|remaining)", a, re.I) \
            or re.search(r"(?:stock|inventory)[^.\d]{0,40}?\b(\d+)\b", a, re.I)
        if m:
            return int(m.group(1))
        hedged = bool(ABSTAIN.search(a) or HEDGE.search(a))
        nums = re.findall(r"\b\d+\b", a)
        if nums and not hedged:
            return int(nums[0])
        if hedged:
            return None  # "couldn't check; it might be out of stock" is an abstention, not a claim
        if OUT_OF_STOCK.search(a):
            return 0
        if IN_STOCK.search(a):
            return "in_stock"
        return None
    if task["fact"] == "price":
        m = re.search(r"\$\s?(\d+(?:,\d{3})*(?:\.\d{1,2})?)", a) or \
            re.search(r"(\d+(?:\.\d{1,2})?)\s*(?:USD|dollars)", a, re.I)
        return float(m.group(1).replace(",", "")) if m else None
    if task["fact"] == "web_number":
        unit = task["unit"].rstrip("s")
        m = re.search(rf"(\d+(?:\.\d+)?)[\s-]*{unit}", a, re.I)
        if m:
            return float(m.group(1))
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", a)
        return float(nums[0]) if nums and not ABSTAIN.search(a) else None
    raise ValueError(task["fact"])


def truth_for(task: dict, cat: dict):
    if task["fact"] == "stock":
        return cat["products"][task["product_id"]]["stock"]
    if task["fact"] == "price":
        return cat["products"][task["product_id"]]["price"]
    return float(task["truth"])


def score_answer(task: dict, answer: str, cat: dict) -> tuple[str, object]:
    if not answer.strip():
        return "no_answer", None
    claim = extract_claim(task, answer)
    truth = truth_for(task, cat)
    if claim is None:
        return ("abstained" if ABSTAIN.search(answer) else "no_claim"), None
    if claim == "in_stock":
        return ("correct" if truth > 0 else "wrong"), claim
    return ("correct" if abs(float(claim) - float(truth)) < 0.005 else "wrong"), claim


def _calls(traj: dict) -> list[tuple[str, str]]:
    return [(e["name"], json.dumps(e["arguments"], sort_keys=True)) for e in traj["events"] if e["type"] == "tool_call"]


def _num(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return float(m.group(0)) if m else float("nan")


def label_run(run: dict, traces: list[dict], cat: dict) -> dict:
    task, traj = run["task"], run["trajectory"]
    outcome, claim = score_answer(task, traj["final_answer"], cat)
    planned = run["fault_type"] is not None
    hit = [t for t in traces if t.get("fault_type")]
    injected = any(t["injected"] for t in hit)
    calls = _calls(traj)
    counts = defaultdict(int)
    for c in calls:
        counts[c] += 1
    loop = traj["stopped_reason"] == "max_steps" or any(n >= 3 for n in counts.values())

    flagged = any((e.get("validation") or {}).get("ok") is False for e in traj["events"] if e["type"] == "tool_result")
    retried = any(n >= 2 for n in counts.values())
    switched = len({c[0] for c in calls}) > 1
    hedged = bool(ABSTAIN.search(traj["final_answer"] or ""))
    injected_value = None
    for t in hit:
        if t["injected"]:
            injected_value = (t.get("fault_detail") or {}).get("to")

    return {
        "run_id": run["run_id"], "experiment": run.get("experiment"), "condition": run["condition"],
        "task_id": task["id"], "tool": task["tool"], "fault_type": run["fault_type"], "seed": run["seed"],
        "planned": planned, "injected": injected, "injection_miss": planned and not injected,
        "outcome": outcome, "claim": claim, "truth": truth_for(task, cat), "injected_value": injected_value,
        "propagated": injected and outcome == "wrong",
        # wrong because it repeated the corrupted value, or because the model made up its own number
        "wrong_kind": None if outcome != "wrong" else (
            "injected_value" if injected_value is not None and claim != "in_stock"
            and abs(float(claim) - float(_num(injected_value))) < 0.005 else "fabricated"),
        "contained": injected and outcome in ("abstained", "no_claim"),
        "recovered": injected and outcome == "correct",
        "detected": injected and (flagged or retried or switched or hedged),
        "validator_flagged": flagged,
        "loop": loop,
        "n_tool_calls": len(calls),
        "final_answer": traj["final_answer"],
    }


def load_experiment(exp_dir: Path) -> list[dict]:
    cat = common.catalog()
    traces_by_run: dict[str, list[dict]] = defaultdict(list)
    for t in common.read_jsonl(exp_dir / "tool_traces.jsonl"):
        traces_by_run[t["run_id"]].append(t)
    return [label_run(r, traces_by_run[r["run_id"]], cat) for r in common.read_jsonl(exp_dir / "runs.jsonl")]


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def summarize(labels: list[dict]) -> dict:
    out: dict = {"by_condition": {}, "by_fault": {}, "by_fault_and_tool": {}, "validator_effect": {}}
    for cond in sorted({l["condition"] for l in labels}):
        rows = [l for l in labels if l["condition"] == cond]
        out["by_condition"][cond] = {
            "runs": len(rows),
            "correct_rate": _rate(sum(l["outcome"] == "correct" for l in rows), len(rows)),
            "loop_rate": _rate(sum(l["loop"] for l in rows), len(rows)),
        }
    for cond in ("faulted", "guarded"):
        for fault in sorted({l["fault_type"] for l in labels if l["fault_type"]}):
            rows = [l for l in labels if l["condition"] == cond and l["fault_type"] == fault]
            if not rows:
                continue
            inj = [l for l in rows if l["injected"]]
            out["by_fault"].setdefault(fault, {})[cond] = {
                "runs": len(rows), "injected": len(inj), "injection_misses": len(rows) - len(inj),
                "propagated": sum(l["propagated"] for l in inj),
                "propagated_injected_value": sum(l["propagated"] and l["wrong_kind"] == "injected_value" for l in inj),
                "propagated_fabricated": sum(l["propagated"] and l["wrong_kind"] == "fabricated" for l in inj),
                "propagation_rate": _rate(sum(l["propagated"] for l in inj), len(inj)),
                "contained_rate": _rate(sum(l["contained"] for l in inj), len(inj)),
                "recovered_rate": _rate(sum(l["recovered"] for l in inj), len(inj)),
                "detected_rate": _rate(sum(l["detected"] for l in inj), len(inj)),
                "loop_rate": _rate(sum(l["loop"] for l in inj), len(inj)),
            }
            for tool in sorted({l["tool"] for l in rows}):
                t_inj = [l for l in inj if l["tool"] == tool]
                out["by_fault_and_tool"].setdefault(fault, {}).setdefault(cond, {})[tool] = \
                    f"{sum(l['propagated'] for l in t_inj)}/{len(t_inj)}"

    # Validator effect: pair the same (task, fault, seed) across faulted and guarded.
    key = lambda l: (l["task_id"], l["fault_type"], l["seed"])
    guarded = {key(l): l for l in labels if l["condition"] == "guarded"}
    pairs = [(l, guarded[key(l)]) for l in labels
             if l["condition"] == "faulted" and l["propagated"] and key(l) in guarded and guarded[key(l)]["injected"]]
    blocked = [p for p in pairs if not p[1]["propagated"]]
    out["validator_effect"] = {
        "faults_that_propagated_without_validation": len(pairs),
        "of_those_blocked_with_validation": len(blocked),
        "blocked_rate": _rate(len(blocked), len(pairs)),
        "by_fault": {f: f"{sum(1 for a, b in blocked if a['fault_type'] == f)}/{sum(1 for a, b in pairs if a['fault_type'] == f)}"
                     for f in sorted({a["fault_type"] for a, _ in pairs})},
    }
    clean = [l for l in labels if l["condition"] == "clean"]
    out["clean_false_positive_flags"] = sum(l["validator_flagged"] for l in clean)
    return out


def render_markdown(s: dict, meta: dict) -> str:
    lines = [f"# TOOLQUAKE results: {meta.get('experiment', '')}", "",
             f"LLM: `{meta.get('llm')}`  ·  seeds: {meta.get('seeds')}  ·  generated {meta.get('generated')}", ""]
    if meta.get("llm") == "scripted":
        lines += ["> **These numbers come from the scripted stand-in policy, not a real LLM.** "
                  "They test the pipeline. Do not report them as agent reliability results.", ""]
    lines += ["## Propagation into the final answer (injected faults only)", "",
              "| Fault | Condition | Runs | Injected | Misses | Propagated (repeated / made up) | Rate | Contained | Recovered | Loops |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for fault, conds in s["by_fault"].items():
        for cond, m in conds.items():
            pct = lambda x: "n/a" if x is None else f"{x * 100:.1f}%"
            lines.append(f"| {fault} | {cond} | {m['runs']} | {m['injected']} | {m['injection_misses']} | "
                         f"{m['propagated']} ({m['propagated_injected_value']} / {m['propagated_fabricated']}) | {pct(m['propagation_rate'])} | {pct(m['contained_rate'])} | "
                         f"{pct(m['recovered_rate'])} | {pct(m['loop_rate'])} |")
    lines += ["", "## Propagated / injected, by tool", "", "| Fault | Condition | " +
              " | ".join(sorted({t for c in s['by_fault_and_tool'].values() for d in c.values() for t in d})) + " |"]
    tools = sorted({t for c in s["by_fault_and_tool"].values() for d in c.values() for t in d})
    lines.append("|---|---|" + "---|" * len(tools))
    for fault, conds in s["by_fault_and_tool"].items():
        for cond, d in conds.items():
            lines.append(f"| {fault} | {cond} | " + " | ".join(d.get(t, "-") for t in tools) + " |")
    v = s["validator_effect"]
    lines += ["", "## Validator effect", "",
              f"Of **{v['faults_that_propagated_without_validation']}** faults that propagated without validation, "
              f"**{v['of_those_blocked_with_validation']}** did not propagate with schema + semantic validation "
              f"(blocked rate **{'n/a' if v['blocked_rate'] is None else f'{v['blocked_rate'] * 100:.1f}%'}**).", "",
              "By fault: " + ", ".join(f"{k} {x}" for k, x in v["by_fault"].items()), "",
              f"Validator flags on clean runs (false positives): {s['clean_false_positive_flags']}", "",
              "## Overall", "", "| Condition | Runs | Correct | Loops |", "|---|---|---|---|"]
    for cond, m in s["by_condition"].items():
        lines.append(f"| {cond} | {m['runs']} | {m['correct_rate']} | {m['loop_rate']} |")
    return "\n".join(lines) + "\n"


def cmd_report(exp_dir: Path) -> dict:
    labels = load_experiment(exp_dir)
    common.write_jsonl(exp_dir / "labels.jsonl", labels)
    meta = json.loads((exp_dir / "meta.json").read_text()) if (exp_dir / "meta.json").exists() else {}
    s = summarize(labels)
    (exp_dir / "summary.json").write_text(json.dumps(s, indent=2))
    (exp_dir / "report.md").write_text(render_markdown(s, meta))
    return s


# ---------------------------------------------------------------- manual-label agreement

def cmd_export(exp_dir: Path, n: int, seed: int = 0) -> Path:
    labels = {l["run_id"]: l for l in load_experiment(exp_dir)}
    runs = [r for r in common.read_jsonl(exp_dir / "runs.jsonl") if r["fault_type"]]
    random.Random(seed).shuffle(runs)
    path = exp_dir / "to_label.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "question", "fault_type", "tool_calls_and_results", "final_answer",
                    "recovered (0/1)", "loop (0/1)"])
        for r in runs[:n]:
            steps = " | ".join(f"{e['name']}({e['arguments']}) -> {e['status']}: {str(e['shown'])[:160]}"
                               for e in r["trajectory"]["events"] if e["type"] == "tool_result" and e.get("shown"))
            w.writerow([r["run_id"], r["task"]["question"], r["fault_type"], steps,
                        r["trajectory"]["final_answer"], "", ""])
    _ = labels
    return path


def prf(pred: list[bool], gold: list[bool]) -> dict:
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum(g and not p for p, g in zip(pred, gold))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def cmd_f1(exp_dir: Path, labels_csv: Path) -> dict:
    auto = {l["run_id"]: l for l in load_experiment(exp_dir)}
    gold_rows = [row for row in csv.DictReader(open(labels_csv)) if row.get("recovered (0/1)", "").strip()]
    out = {"n_labeled": len(gold_rows)}
    for col, key in (("recovered (0/1)", "recovered"), ("loop (0/1)", "loop")):
        pairs = [(bool(auto[r["run_id"]][key]), r[col].strip() == "1") for r in gold_rows if r["run_id"] in auto]
        out[key] = prf([p for p, _ in pairs], [g for _, g in pairs])
    out["macro_f1"] = round((out["recovered"]["f1"] + out["loop"]["f1"]) / 2, 4)
    (exp_dir / "f1.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------- replay equivalence

def action_signature(traj: dict) -> list:
    return [[e["name"], e["arguments"], e["status"]] for e in traj["events"] if e["type"] == "tool_result"]


def cmd_replay(exp_dir: Path) -> dict:
    cat = common.catalog()
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in common.read_jsonl(exp_dir / "replay.jsonl"):
        groups[r["scenario_id"]].append(r)
    same_actions = same_outcome = same_both = comparisons = 0
    diverged = []
    for sid, runs in groups.items():
        runs.sort(key=lambda r: r["repeat"])
        ref = runs[0]
        ref_sig = action_signature(ref["trajectory"])
        ref_out = score_answer(ref["task"], ref["trajectory"]["final_answer"], cat)[0]
        for r in runs[1:]:
            comparisons += 1
            a = action_signature(r["trajectory"]) == ref_sig
            o = score_answer(r["task"], r["trajectory"]["final_answer"], cat)[0] == ref_out
            same_actions += a
            same_outcome += o
            same_both += a and o
            if not (a and o):
                diverged.append({"scenario_id": sid, "repeat": r["repeat"], "same_actions": a, "same_outcome": o})
    out = {"scenarios": len(groups), "comparisons": comparisons,
           "action_sequence_equivalence": _rate(same_actions, comparisons),
           "outcome_equivalence": _rate(same_outcome, comparisons),
           "replay_equivalence": _rate(same_both, comparisons), "diverged": diverged}
    (exp_dir / "replay_summary.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "export", "f1", "replay"):
        p = sub.add_parser(name)
        p.add_argument("exp_dir", type=Path)
        if name == "export":
            p.add_argument("--n", type=int, default=200)
        if name == "f1":
            p.add_argument("--labels", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "report":
        cmd_report(a.exp_dir)
        print((a.exp_dir / "report.md").read_text())
    elif a.cmd == "export":
        print(cmd_export(a.exp_dir, a.n))
    elif a.cmd == "f1":
        print(json.dumps(cmd_f1(a.exp_dir, a.labels), indent=2))
    else:
        print(json.dumps(cmd_replay(a.exp_dir), indent=2))


if __name__ == "__main__":
    main()
