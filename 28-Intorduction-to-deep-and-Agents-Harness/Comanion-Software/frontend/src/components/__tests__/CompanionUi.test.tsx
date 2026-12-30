import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ArtifactCard } from "../ArtifactCard";
import { CompanionChat } from "../CompanionChat";
import { HitlApprovalModal } from "../HitlApprovalModal";
import type { ChatTurn, PendingApprovalItem, ThreadSummary, UIArtifact } from "../../api/types";

afterEach(() => {
  cleanup();
});

describe("ArtifactCard rich renderers", () => {
  it("renders email_draft visually and triggers HITL send prompt", () => {
    const onAsk = vi.fn();
    const artifact: UIArtifact = {
      type: "email_draft",
      title: "Founder Follow-up",
      data: {
        draft_id: 7,
        to_email: "maya@velvetvine.co",
        subject: "Quick check-in on Q4 retainer",
        body: "Hi Maya, wanted to share a 2-week discovery sprint option.",
      },
    };

    render(<ArtifactCard artifact={artifact} onAskCompanion={onAsk} />);
    expect(screen.getByText(/Quick check-in on Q4 retainer/)).toBeInTheDocument();
    expect(screen.getByText(/maya@velvetvine.co/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Send via HITL Approval/i }));
    expect(onAsk).toHaveBeenCalledWith(expect.stringContaining("#7"));
  });

  it("renders deal_card, table, and supports toggling raw JSON", () => {
    const dealArtifact: UIArtifact = {
      type: "deal_card",
      title: "Stalled Proposal",
      data: {
        title: "Northstar SEO Retainer",
        company_name: "Northstar Logistics",
        amount: 24000,
        stage: "proposal_sent",
        days_since_activity: 9,
        recommended_offer: "Paid Discovery Sprint ($3,000)",
      },
    };

    render(<ArtifactCard artifact={dealArtifact} />);
    expect(screen.getByText("Northstar SEO Retainer")).toBeInTheDocument();
    expect(screen.getByText("$24,000")).toBeInTheDocument();
    expect(screen.getByText(/9d silent/)).toBeInTheDocument();

    fireEvent.click(screen.getByTitle("Toggle raw JSON"));
    expect(screen.getByText(/"days_since_activity": 9/)).toBeInTheDocument();
  });

  it("renders structured table columns and rows", () => {
    const tableArtifact: UIArtifact = {
      type: "table",
      title: "Weighted Pipeline",
      data: {
        columns: ["stage", "weighted_value"],
        rows: [
          { stage: "proposal_sent", weighted_value: "$45,000" },
          { stage: "negotiation", weighted_value: "$30,000" },
        ],
      },
    };

    render(<ArtifactCard artifact={tableArtifact} />);
    expect(screen.getByText("proposal_sent")).toBeInTheDocument();
    expect(screen.getByText("$45,000")).toBeInTheDocument();
  });
});

describe("CompanionChat thread history switcher", () => {
  it("opens recent threads and allows switching or creating a new thread", () => {
    const onSelect = vi.fn();
    const onNew = vi.fn();
    const threads: ThreadSummary[] = [
      {
        thread_id: "ui-alpha",
        last_message_preview: "Audit stalled proposals",
        message_count: 4,
        has_pending_interrupt: true,
        updated_at: "2026-12-26T10:00:00",
      },
    ];

    render(
      <CompanionChat
        threadId="ui-current"
        threads={threads}
        turns={[]}
        streaming={false}
        onSend={vi.fn()}
        onOpenApprovals={vi.fn()}
        onSelectThread={onSelect}
        onNewThread={onNew}
      />
    );

    fireEvent.click(screen.getByTitle("Thread History"));
    expect(screen.getByText("Audit stalled proposals")).toBeInTheDocument();
    expect(screen.getByText("HITL")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Audit stalled proposals"));
    expect(onSelect).toHaveBeenCalledWith("ui-alpha");

    fireEvent.click(screen.getByTitle("New Thread"));
    expect(onNew).toHaveBeenCalledTimes(1);
  });

  it("renders wide split view with pointer card on left and analytical DETAILS table on right", () => {
    const onSend = vi.fn();
    const turns: ChatTurn[] = [
      {
        id: "t-1",
        role: "assistant",
        content: "Here is your pipeline breakdown.",
        artifacts: [
          {
            type: "analytics_view",
            title: "Pipeline Forecast",
            data: {
              kpis: [{ label: "Open Pipeline", value: "$120K" }],
              columns: ["title", "stage", "amount"],
              rows: [
                { title: "Velvet Retainer", stage: "proposal_sent", amount: 24000 },
                { title: "Northstar SEO", stage: "negotiation", amount: 18000 },
              ],
            },
          },
        ],
      },
    ];

    render(
      <CompanionChat
        threadId="ui-wide"
        threads={[]}
        turns={turns}
        streaming={false}
        wide={true}
        onToggleWide={vi.fn()}
        onSend={onSend}
        onOpenApprovals={vi.fn()}
        onSelectThread={vi.fn()}
        onNewThread={vi.fn()}
      />
    );

    // Left rail pointer card
    expect(screen.getByText(/2 rows · shown on the right/i)).toBeInTheDocument();
    // Right DETAILS pane header, KPI, and clickable entity name
    expect(screen.getByText("Details")).toBeInTheDocument();
    expect(screen.getByText("1 of 1")).toBeInTheDocument();
    expect(screen.getByText("$120K")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Velvet Retainer" }));
    expect(onSend).toHaveBeenCalledWith(expect.stringContaining("Velvet Retainer"));
  });
});

describe("HitlApprovalModal decision flow", () => {
  it("submits approve and reject decisions for pending tool calls", () => {
    const onDecide = vi.fn();
    const approval: PendingApprovalItem = {
      interrupt_id: "intr-1",
      thread_id: "ui-alpha",
      agent_name: "outreach_agent",
      tool_name: "send_email",
      risk_tier: "tier_3",
      args: { draft_id: 7 },
      allowed_decisions: ["approve", "edit", "reject"],
    };

    render(
      <HitlApprovalModal
        approvals={[approval]}
        busy={false}
        onClose={vi.fn()}
        onDecide={onDecide}
      />
    );

    expect(screen.getByText("send_email")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Approve/i }));
    expect(onDecide).toHaveBeenCalledWith(approval, "approve");
  });
});
