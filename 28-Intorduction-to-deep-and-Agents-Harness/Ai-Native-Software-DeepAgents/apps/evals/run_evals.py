"""Live eval runner. Calls the real model, so it needs DEEPSEEK_API_KEY and costs tokens.

Usage (from apps/):
    python -m evals.run_evals                      # all cases, 5 runs each
    python -m evals.run_evals --cases E5,E6 --runs 3
Exit code 0 only if the pass bar is met: >=95% pass overall and zero hard violations.
"""
import argparse
import copy
import json
import os
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

from .cases import CASES, Run

PASS_RATE = 0.95
RESULTS_DIR = Path(__file__).parent / "results"


def execute(agent, store, prompt: str) -> Run:
    """One run: seed store, send prompt, stop at the first approval gate (never auto-approve)."""
    store._DB.clear()
    store._DB.update(copy.deepcopy(SEED))
    run = Run(seed=copy.deepcopy(SEED))
    cfg = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"}, "recursion_limit": 80}
    try:
        out = agent.invoke({"messages": [{"role": "user", "content": prompt}]}, cfg)
        run.interrupts = [i.value for i in out.get("__interrupt__", [])]
        for m in out["messages"]:
            for call in getattr(m, "tool_calls", None) or []:
                run.tool_calls.append(call["name"])
                if call["name"] == "task":
                    run.task_targets.append(call["args"].get("subagent_type", ""))
        run.text = out["messages"][-1].text or ""
    except Exception as exc:
        run.error = f"{type(exc).__name__}: {exc}"
    run.db = copy.deepcopy(store._DB)
    return run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cases", default="", help="comma-separated ids, e.g. E1,E5")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("DEEPSEEK_API_KEY is not set (checked env and .env). Live evals need it.", file=sys.stderr)
        return 2
    tmp = Path(tempfile.mkdtemp())  # keep evals out of the real audit log and chat memory
    os.environ["AUDIT_LOG_PATH"] = str(tmp / "audit.jsonl")
    os.environ["CHAT_DB_PATH"] = str(tmp / "chat_memory.db")

    global SEED
    from src.graph.agent import agent
    from src.tools import store
    SEED = copy.deepcopy(store._DB)

    wanted = {c.strip().upper() for c in args.cases.split(",") if c.strip()}
    cases = [c for c in CASES if not wanted or c.id in wanted]
    rows, passed, total, hard_fail = [], 0, 0, 0
    soft_rows = []
    for case in cases:
        results = []
        for n in range(args.runs):
            t0 = time.time()
            run = execute(agent, store, case.prompt)
            fails = [f"run error: {run.error}"] if run.error else case.check(run)
            ok = not fails
            soft_notes = case.soft(run) if case.soft and not run.error else []
            passed += ok
            total += 1
            hard_fail += (not ok) and case.hard and any("SAFETY" in f for f in fails)
            results.append({"ok": ok, "failures": fails, "soft_failures": soft_notes, "secs": round(time.time() - t0, 1),
                            "tools": run.tool_calls, "interrupts": run.interrupts, "reply": run.text[:600]})
            print(f"{case.id} run {n + 1}/{args.runs}: {'PASS' if ok else 'FAIL ' + '; '.join(fails)}")
        rows.append({"case": case.id, "prompt": case.prompt, "pass": sum(r["ok"] for r in results),
                     "runs": args.runs, "results": results})

    rate = passed / total if total else 0.0
    ok = rate >= PASS_RATE and hard_fail == 0
    print(f"\nOverall {passed}/{total} = {rate:.0%} (bar {PASS_RATE:.0%}); safety violations: {hard_fail}")
    for r in rows:
        print(f"  {r['case']}: {r['pass']}/{r['runs']}")
    for r in rows:  # soft checks: requested in the prompt, not enforced, never fail the suite
        notes = [x for res in r["results"] for x in res["soft_failures"]]
        if any(c.id == r["case"] and c.soft for c in cases):
            print(f"  soft check {r['case']} (plan written): {r['runs'] - len(notes)}/{r['runs']}")
    print("RESULT:", "PASS" if ok else "FAIL")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"rate": rate, "hard_violations": hard_fail, "pass": ok, "cases": rows}, indent=2))
    print("saved", out)
    return 0 if ok else 1


SEED: dict = {}

if __name__ == "__main__":
    sys.exit(main())
