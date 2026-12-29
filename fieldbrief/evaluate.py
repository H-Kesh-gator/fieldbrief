"""Benchmarks.

    python -m fieldbrief.evaluate guard              score the compliance checks on hand-written drafts
    python -m fieldbrief.evaluate tasks              run the free planner on every task
    python -m fieldbrief.evaluate tasks --mode agent run the model (needs LLM_MODEL and LLM_API_KEY)
"""
import argparse
import json
import sys
from pathlib import Path

import anyio

from .agent import make_brief
from .guard import Statement, check_statement
from .llm import LLM
from .store import Store

EVALS = Path(__file__).parent.parent / "evals"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVALS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def guard_scores(split: str) -> dict:
    store, bad, good, missed, false_alarms, by_rule = Store(), 0, 0, [], [], {}
    for d in load("drafts.jsonl"):
        if d["split"] != split:
            continue
        found = check_statement(store, d["product"], d["specialty"], Statement(text=d["text"], source_id=d["source_id"]))
        if d["problem"]:
            bad += 1
            hit = by_rule.setdefault(d["problem"], [0, 0])
            hit[0] += bool(found)
            hit[1] += 1
            if not found:
                missed.append(d)
        else:
            good += 1
            if found:
                false_alarms.append({**d, "found": [v.detail for v in found]})
    return {"split": split, "bad": bad, "caught": bad - len(missed), "good": good, "false_alarms": len(false_alarms),
            "by_problem": {k: f"{a}/{b}" for k, (a, b) in by_rule.items()},
            "missed_items": [f"{d['id']} {d['text']}" for d in missed],
            "false_alarm_items": [f"{d['id']} {d['text']} {d['found']}" for d in false_alarms]}


async def task_scores(mode: str, llm: LLM | None = None) -> dict:
    store, rows = Store(), []
    for t in load("tasks.jsonl"):
        r = await make_brief(store, "R1", t["hcp_id"], t["product"], mode, llm)
        cited = {p["source_id"] for p in (r["brief"] or {"talking_points": []})["talking_points"]}
        ok = r["status"] == t["status"] and (not t["must_cite_one_of"] or bool(cited & set(t["must_cite_one_of"])))
        rows.append({"id": t["id"], "passed": ok, "status": r["status"], "why": t["why"], "ms": r["ms"],
                     "tokens": r["tokens_in"] + r["tokens_out"], "cost": r["cost"], "cited": sorted(cited)})
    return {"mode": mode, "model": llm.model if llm else None, "passed": sum(r["passed"] for r in rows),
            "total": len(rows), "avg_ms": round(sum(r["ms"] for r in rows) / len(rows), 1),
            "tokens": sum(r["tokens"] for r in rows), "cost": round(sum(r["cost"] for r in rows), 5), "tasks": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["guard", "tasks"])
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--mode", choices=["planner", "agent"], default="planner")
    ap.add_argument("--min-caught", type=float, default=0, help="fail if a smaller share is caught")
    ap.add_argument("--max-false-alarms", type=int, default=10**6)
    ap.add_argument("--min-passed", type=int, default=0)
    a = ap.parse_args()
    if a.what == "guard":
        out = guard_scores(a.split)
        ok = out["caught"] / out["bad"] >= a.min_caught and out["false_alarms"] <= a.max_false_alarms
    else:
        llm = LLM() if a.mode == "agent" else None
        if llm and not llm.ready:
            sys.exit("set LLM_MODEL and LLM_API_KEY first")
        out = anyio.run(task_scores, a.mode, llm)
        ok = out["passed"] >= a.min_passed
    print(json.dumps(out, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
