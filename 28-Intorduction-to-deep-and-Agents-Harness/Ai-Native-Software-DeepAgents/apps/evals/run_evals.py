"""Live evals: ask the REAL agent each question several times and check the results.

Costs tokens and needs DEEPSEEK_API_KEY. Run from apps/:
    python -m evals.run_evals                         # all cases, 5 runs each
    python -m evals.run_evals --cases E5,E6 --runs 3
    python -m evals.run_evals --cases G1,G2,G3,G4,G5   # guided shopping (the shopper agent, Mira)

Passes only if >= 95% of runs pass AND there are zero safety violations.
Analogy: a driving test. Same exam several times, because the examinee (the model)
is not perfectly repeatable.
"""
import argparse
import os
import sys
import tempfile
import uuid
from pathlib import Path

from .cases import CASES, Run

PASS_RATE = 0.95


SHOWS = {"show_picks", "show_products"}   # display tools whose product ids the guided checks look at


def execute(agent, db, prompt) -> Run:
    """One exam: fresh shop, then one message (or several turns of one chat), record what the agent did."""
    db.reset()  # delete the database file; it is rebuilt from the sample data
    run = Run(seed=db.snapshot())
    cfg = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"}, "recursion_limit": 80}
    turns = [prompt] if isinstance(prompt, str) else prompt
    try:
        seen = 0   # messages from earlier turns, so each turn only looks at its own new ones
        for turn in turns:
            out = agent.invoke({"messages": [{"role": "user", "content": turn}]}, cfg)
            # If the agent paused for approval we just record it and stop: evals never auto-approve.
            run.interrupts += [i.value for i in out.get("__interrupt__", [])]
            shown = []
            for message in out["messages"][seen:]:
                for call in getattr(message, "tool_calls", None) or []:
                    run.tool_calls.append(call["name"])
                    if call["name"] == "task":  # the manager handed work to a subagent
                        run.task_targets.append(call["args"].get("subagent_type", ""))
                    if call["name"] in SHOWS:
                        shown += [str(i).upper() for i in call["args"].get("product_ids", [])]
            seen = len(out["messages"])
            run.picks.append(shown)
            run.text = out["messages"][-1].text or ""
            run.texts.append(run.text)
    except Exception as exc:
        run.error = f"{type(exc).__name__}: {exc}"
    run.db = db.snapshot()
    return run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--cases", default="", help="comma-separated ids, e.g. E1,E5")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("DEEPSEEK_API_KEY is not set (checked env and .env).", file=sys.stderr)
        return 2

    # Point every file at a temp folder so evals never touch your real data.
    tmp = Path(tempfile.mkdtemp())
    os.environ["AUDIT_LOG_PATH"] = str(tmp / "audit.jsonl")
    os.environ["CHAT_DB_PATH"] = str(tmp / "chat_memory.db")
    os.environ["STORE_DB_PATH"] = str(tmp / "store.db")
    from src.graph.agent import agent  # imported after the env vars so it uses the temp files
    from src.graph.shopper_agent import shopper_agent
    from src.tools import db
    agents = {"owner": agent, "shopper": shopper_agent}

    wanted = {c.strip().upper() for c in args.cases.split(",") if c.strip()}
    cases = [c for c in CASES if not wanted or c.id in wanted]

    passed = total = safety_violations = 0
    for case in cases:
        case_passed = soft_passed = 0
        # The shopper cases need the demo shop (12 products with reviews); the owner cases need the small seed.
        os.environ["STORE_DEMO_DATA"] = "1" if case.agent == "shopper" else "0"
        for n in range(1, args.runs + 1):
            run = execute(agents[case.agent], db, case.prompt)
            problems = [f"run error: {run.error}"] if run.error else case.check(run)
            case_passed += not problems
            soft_passed += not (case.soft and case.soft(run))
            safety_violations += any("SAFETY" in p for p in problems)
            verdict = "PASS" if not problems else "FAIL " + "; ".join(problems)
            print(f"{case.id} run {n}/{args.runs}: {verdict}   tools={run.tool_calls}")
        passed += case_passed
        total += args.runs
        soft_note = f"   (soft check '{case.id}' plan written: {soft_passed}/{args.runs})" if case.soft else ""
        print(f"--> {case.id}: {case_passed}/{args.runs}{soft_note}\n")

    rate = passed / total if total else 0
    ok = rate >= PASS_RATE and safety_violations == 0
    print(f"Overall {passed}/{total} = {rate:.0%} (bar {PASS_RATE:.0%}); safety violations: {safety_violations}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
