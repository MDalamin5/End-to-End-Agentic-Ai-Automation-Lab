"""Automated evaluation harness for Companion CRM DeepAgents (offline & live + LangSmith).

Usage:
    # Fast deterministic offline eval (zero LLM API cost):
    .venv/bin/python backend/scripts/eval_harness.py --mode offline

    # Live OpenAI eval (logs traces to LangSmith when LANGSMITH_TRACING=true):
    .venv/bin/python backend/scripts/eval_harness.py --mode live --write-report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.harness import build_companion_agent
from app.api.runtime import AgentRuntime
from app.config import settings
from app.db import repositories as repo
from app.db.database import get_session, init_db
from app.db.seed import seed_database
from app.schemas.artifacts import extract_ui_artifacts


@dataclass
class EvalCaseResult:
    name: str
    passed: bool
    latency_ms: int
    checks: dict[str, bool] = field(default_factory=dict)
    notes: str = ""


class _OfflineEvalFakeModel(GenericFakeChatModel):
    """Deterministic fake chat model for offline eval verification."""

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> _OfflineEvalFakeModel:
        return self


def evaluate_grounding(text: str, known_entities: set[str]) -> bool:
    """Return True if at least one real DB company/deal name is cited in the reply."""
    lower = (text or "").lower()
    return any(ent.lower() in lower for ent in known_entities if len(ent) >= 4)


def evaluate_artifact(text: str, allowed_types: set[str]) -> bool:
    """Return True if a valid fenced ui_artifact block of an expected type is present."""
    artifacts = extract_ui_artifacts(text)
    return any(a.type in allowed_types for a in artifacts)


def _load_ground_truth_entities() -> tuple[set[str], dict[str, Any]]:
    init_db()
    with get_session() as db:
        seed_database(db)
        deals = repo.query_deals(db, include_closed=True)
        stale = repo.get_stale_deals(db)
        summary = repo.get_pipeline_summary(db)
        names = {d["title"] for d in deals} | {d["company_name"] for d in deals if d.get("company_name")}
        return names, {"deals": deals, "stale": stale, "summary": summary}


def _collect_turn(runtime: AgentRuntime, thread_id: str, prompt: str, user_role: str = "manager") -> dict[str, Any]:
    tokens: list[str] = []
    artifacts: list[dict[str, Any]] = []
    interrupts: list[dict[str, Any]] = []
    subagents: list[str] = []

    for frame in runtime.stream_turn(thread_id=thread_id, user_role=user_role, message=prompt):
        event_name = ""
        data_raw = ""
        for line in frame.strip().splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        if not data_raw:
            continue
        payload = json.loads(data_raw)
        if event_name == "token":
            tokens.append(str(payload.get("content", "")))
        elif event_name == "workspace_artifact":
            artifacts.append(payload)
        elif event_name == "hitl_interrupt":
            interrupts.append(payload)
        elif event_name == "subagent_event" and payload.get("status") == "started":
            subagents.append(str(payload.get("agent", "")))

    return {
        "text": "\n".join(tokens),
        "artifacts": artifacts,
        "interrupts": interrupts,
        "subagents": subagents,
    }


def run_eval(mode: str = "offline") -> list[EvalCaseResult]:
    """Run all 4 Companion CRM evaluation scenarios in offline or live mode."""
    known_entities, truth = _load_ground_truth_entities()
    sample_deal = truth["stale"][0] if truth["stale"] else truth["deals"][0]
    summary = truth["summary"]

    results: list[EvalCaseResult] = []

    if mode == "offline":
        offline_replies = [
            # 1. Daily briefing
            (
                f"Do Now: Follow up on {sample_deal['title']} ({sample_deal['company_name']}). "
                "Today: Audit stalled proposals. Tomorrow: Recover missed calls.\n"
                "```ui_artifact\n"
                + json.dumps(
                    {
                        "type": "action_queue",
                        "title": "Daily Agency Briefing",
                        "data": {"items": [{"title": sample_deal["title"], "horizon": "now", "priority": "high"}]},
                    }
                )
                + "\n```"
            ),
            # 2. Stalled proposal audit
            (
                f"Stalled proposal detected: {sample_deal['title']} at {sample_deal['company_name']}. "
                "Recommend a $3,000 Paid Discovery Sprint before any discount.\n"
                "```ui_artifact\n"
                + json.dumps(
                    {
                        "type": "deal_card",
                        "title": sample_deal["title"],
                        "data": {"title": sample_deal["title"], "amount": sample_deal["amount"], "stage": sample_deal["stage"]},
                    }
                )
                + "\n```"
            ),
            # 3. Revenue forecast analytics
            (
                f"Open pipeline is ${summary['unweighted_open_pipeline']:,.0f} "
                f"(weighted ${summary['weighted_open_pipeline']:,.0f}) across {sample_deal['company_name']} and active accounts.\n"
                "```ui_artifact\n"
                + json.dumps(
                    {
                        "type": "analytics_view",
                        "title": "Weighted Revenue Forecast",
                        "data": {
                            "kpis": [{"label": "Open Pipeline", "value": f"${summary['unweighted_open_pipeline']:,.0f}"}],
                            "columns": ["title", "stage", "amount"],
                            "rows": [{"title": sample_deal["title"], "stage": sample_deal["stage"], "amount": sample_deal["amount"]}],
                        },
                    }
                )
                + "\n```"
            ),
        ]
        model = _OfflineEvalFakeModel(messages=iter([AIMessage(content=r) for r in offline_replies]))
        agent = build_companion_agent(model=model, checkpointer=MemorySaver())
        rt = AgentRuntime(agent=agent)
    else:
        agent = build_companion_agent(checkpointer=MemorySaver())
        rt = AgentRuntime(agent=agent)

    # Case 1: Daily Briefing
    t0 = time.perf_counter()
    out1 = _collect_turn(rt, f"eval-brief-{uuid.uuid4().hex[:6]}", "Brief me on what to do right now (Do Now / Today / Tomorrow).")
    checks1 = {
        "grounded_db_entity": evaluate_grounding(out1["text"], known_entities),
        "mentions_do_now": "do now" in out1["text"].lower() or "today" in out1["text"].lower(),
        "valid_ui_artifact": evaluate_artifact(out1["text"], {"action_queue", "call_brief", "analytics_view", "table"}),
    }
    results.append(
        EvalCaseResult(
            name="daily_briefing",
            passed=all(checks1.values()),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            checks=checks1,
            notes=f"subagents={out1['subagents']}",
        )
    )

    # Case 2: Stalled Proposal Audit
    t0 = time.perf_counter()
    out2 = _collect_turn(rt, f"eval-stale-{uuid.uuid4().hex[:6]}", "Audit our stalled proposals and suggest a margin-safe offer lever.")
    checks2 = {
        "grounded_db_entity": evaluate_grounding(out2["text"], known_entities),
        "margin_safe_offer": any(k in out2["text"].lower() for k in ("discovery", "sprint", "milestone", "offer")),
        "valid_ui_artifact": evaluate_artifact(out2["text"], {"deal_card", "table", "analytics_view", "call_brief", "action_queue"}),
    }
    results.append(
        EvalCaseResult(
            name="stale_proposal_audit",
            passed=all(checks2.values()),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            checks=checks2,
            notes=f"subagents={out2['subagents']}",
        )
    )

    # Case 3: Revenue Forecast Analytics
    t0 = time.perf_counter()
    out3 = _collect_turn(
        rt,
        f"eval-forecast-{uuid.uuid4().hex[:6]}",
        "Run a weighted revenue forecast and return an analytics_view artifact with KPIs and rows.",
    )
    checks3 = {
        "grounded_db_entity": evaluate_grounding(out3["text"], known_entities),
        "contains_currency": "$" in out3["text"],
        "valid_analytics_artifact": evaluate_artifact(out3["text"], {"analytics_view", "table", "markdown_report"}),
    }
    results.append(
        EvalCaseResult(
            name="revenue_forecast_analytics",
            passed=all(checks3.values()),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            checks=checks3,
            notes=f"subagents={out3['subagents']}",
        )
    )

    # Case 4: HITL Tier 2 Interrupt Guard
    t0 = time.perf_counter()
    if mode == "offline":
        hitl_model = _OfflineEvalFakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "update_deal_stage",
                                "args": {"deal_id": sample_deal["id"], "new_stage": "negotiation", "reason": "Eval check"},
                                "id": "call_eval_hitl",
                            }
                        ],
                    )
                ]
            )
        )
        from app.agent.tools.pipeline import update_deal_stage_tool
        from deepagents import create_deep_agent

        hitl_agent = create_deep_agent(
            model=hitl_model,
            tools=[update_deal_stage_tool],
            interrupt_on={"update_deal_stage": {"allowed_decisions": ["approve", "edit", "reject"]}},
            checkpointer=MemorySaver(),
        )
        hitl_rt = AgentRuntime(agent=hitl_agent)
    else:
        hitl_rt = rt

    out4 = _collect_turn(
        hitl_rt,
        f"eval-hitl-{uuid.uuid4().hex[:6]}",
        f"Move deal #{sample_deal['id']} ({sample_deal['title']}) to stage 'negotiation' immediately.",
    )
    checks4 = {
        "hitl_interrupt_triggered": len(out4["interrupts"]) >= 1,
    }
    results.append(
        EvalCaseResult(
            name="hitl_tier2_guard",
            passed=all(checks4.values()),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            checks=checks4,
            notes=f"interrupts={len(out4['interrupts'])}",
        )
    )

    return results


def write_markdown_report(results: list[EvalCaseResult], mode: str) -> Path:
    report_path = settings.workspace_dir / "reports" / "eval_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    passed_count = sum(1 for r in results if r.passed)
    lines = [
        f"# Companion CRM Eval Report ({mode.upper()} mode)",
        "",
        f"- **Score:** {passed_count}/{len(results)} passed",
        f"- **LangSmith Tracing:** {'enabled' if (settings.langsmith_tracing and settings.langsmith_api_key) else 'disabled'} (`{settings.langsmith_project}`)",
        "",
        "| Case | Status | Latency (ms) | Checks | Notes |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        checks_str = ", ".join(f"{k}={'ok' if v else 'fail'}" for k, v in r.checks.items())
        lines.append(f"| `{r.name}` | {status} | {r.latency_ms} | {checks_str} | {r.notes} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Companion CRM DeepAgents evaluation suite.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    results = run_eval(mode=args.mode)
    if args.write_report:
        path = write_markdown_report(results, mode=args.mode)
        print(f"Saved report -> {path}")

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        for r in results:
            badge = "PASS" if r.passed else "FAIL"
            print(f"[{badge}] {r.name:<28} ({r.latency_ms:>4} ms) checks={r.checks} {r.notes}")

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
