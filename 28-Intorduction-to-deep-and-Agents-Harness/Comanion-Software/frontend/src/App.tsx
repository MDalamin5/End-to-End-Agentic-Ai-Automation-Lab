import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import {
  Activity as ActivityIcon,
  Briefcase,
  Building2,
  FolderOpen,
  History,
  LifeBuoy,
  Mail,
  Moon,
  ShieldAlert,
  Sparkles,
  Sun,
  Users,
} from "lucide-react";
import { api } from "./api/client";
import type {
  ChatTurn,
  CompanionBriefing,
  CrmSnapshot,
  HealthResponse,
  NavTab,
  PendingApprovalItem,
  PlanTodo,
  ThreadSummary,
  UIArtifact,
  UserRole,
} from "./api/types";
import { CommandCenter } from "./components/CommandCenter";

const CompanionChat = lazy(() =>
  import("./components/CompanionChat").then((m) => ({ default: m.CompanionChat }))
);
const CrmViews = lazy(() =>
  import("./components/CrmViews").then((m) => ({ default: m.CrmViews }))
);
const HitlApprovalModal = lazy(() =>
  import("./components/HitlApprovalModal").then((m) => ({ default: m.HitlApprovalModal }))
);

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof Sparkles }[] = [
  { id: "command", label: "Command Center", icon: Sparkles },
  { id: "deals", label: "Deals & Pipeline", icon: Briefcase },
  { id: "companies", label: "Companies", icon: Building2 },
  { id: "contacts", label: "Contacts", icon: Users },
  { id: "activities", label: "Activities", icon: ActivityIcon },
  { id: "tickets", label: "Tickets", icon: LifeBuoy },
  { id: "drafts", label: "Email Drafts", icon: Mail },
  { id: "workspace", label: "Workspace", icon: FolderOpen },
  { id: "audit", label: "Audit Logs", icon: History },
];

function parseArtifactsFromContent(content: string): UIArtifact[] {
  const artifacts: UIArtifact[] = [];
  const regex = /```ui_artifact\s*([\s\S]*?)```/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(content)) !== null) {
    try {
      const parsed = JSON.parse(match[1].trim()) as UIArtifact;
      if (parsed && parsed.type && parsed.title) {
        artifacts.push(parsed);
      }
    } catch {
      // Ignore malformed block
    }
  }
  return artifacts;
}

function makeThreadId(): string {
  return `ui-${Math.random().toString(36).slice(2, 10)}`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("command");
  const [userRole, setUserRole] = useState<UserRole>("manager");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return localStorage.getItem("companion_theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  const [threadId, setThreadId] = useState<string>(makeThreadId);
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [drawerMode, setDrawerMode] = useState<"closed" | "compact" | "wide">("closed");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [snapshot, setSnapshot] = useState<CrmSnapshot | null>(null);
  const [briefing, setBriefing] = useState<CompanionBriefing | null>(null);
  const [approvals, setApprovals] = useState<PendingApprovalItem[]>([]);
  const [showApprovals, setShowApprovals] = useState(false);

  const [loadingBriefing, setLoadingBriefing] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [streaming, setStreaming] = useState(false);

  const loadCoreState = useCallback(async () => {
    try {
      const [h, s, b, a, t] = await Promise.all([
        api.getHealth(),
        api.getSnapshot(),
        api.getBriefing(),
        api.getPendingApprovals(),
        api.getThreads(),
      ]);
      setHealth(h);
      setSnapshot(s);
      setBriefing(b);
      setApprovals(a);
      setThreads(t);
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("companion_theme", theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    void loadCoreState();
  }, [loadCoreState]);

  const handleRefreshBriefing = async () => {
    setLoadingBriefing(true);
    try {
      const updated = await api.refreshBriefing();
      setBriefing(updated);
      setSnapshot(await api.getSnapshot());
    } finally {
      setLoadingBriefing(false);
    }
  };

  const handleAcceptAction = async (id: number) => {
    await api.acceptAction(id);
    await loadCoreState();
    setRefreshKey((k) => k + 1);
  };

  const handleSnoozeAction = async (id: number) => {
    await api.snoozeAction(id, "tomorrow");
    await loadCoreState();
  };

  const handleDismissAction = async (id: number) => {
    await api.dismissAction(id);
    await loadCoreState();
  };

  const handleCompleteActivity = async (id: number) => {
    await api.completeActivity(id);
    await loadCoreState();
    setRefreshKey((k) => k + 1);
  };

  const handleDataChanged = useCallback(async () => {
    await loadCoreState();
    setRefreshKey((k) => k + 1);
  }, [loadCoreState]);

  const handleNewThread = () => {
    setThreadId(makeThreadId());
    setTurns([]);
  };

  const handleSelectThread = async (selectedId: string) => {
    setThreadId(selectedId);
    try {
      const state = await api.getThreadState(selectedId);
      const hydrated: ChatTurn[] = [];
      for (const [idx, msg] of state.messages.entries()) {
        if (msg.type === "human" && msg.content) {
          hydrated.push({
            id: msg.id ?? `h-${idx}`,
            role: "user",
            content: msg.content,
          });
        } else if (msg.type === "ai" && msg.content) {
          hydrated.push({
            id: msg.id ?? `ai-${idx}`,
            role: "assistant",
            content: msg.content,
            artifacts: parseArtifactsFromContent(msg.content),
          });
        }
      }
      if (state.todos.length > 0 && hydrated.length > 0) {
        const lastAi = [...hydrated].reverse().find((t) => t.role === "assistant");
        if (lastAi) lastAi.todos = state.todos;
      }
      if (state.pending_interrupts.length > 0) {
        const lastAi = [...hydrated].reverse().find((t) => t.role === "assistant");
        if (lastAi) {
          lastAi.interrupts = state.pending_interrupts;
        } else {
          hydrated.push({
            id: `intr-${selectedId}`,
            role: "assistant",
            content: "Waiting for human-in-the-loop approval.",
            interrupts: state.pending_interrupts,
          });
        }
      }
      setTurns(hydrated);
    } catch {
      setTurns([]);
    }
  };

  const applySseEvent = (
    assistantId: string,
    event: string,
    data: Record<string, unknown>
  ) => {
    setTurns((prev) =>
      prev.map((turn) => {
        if (turn.id !== assistantId) return turn;
        if (event === "token") {
          return { ...turn, content: `${turn.content}${String(data.content ?? "")}` };
        }
        if (event === "plan_update") {
          return { ...turn, todos: (data.todos as PlanTodo[]) ?? [] };
        }
        if (event === "subagent_event") {
          const next = [
            ...(turn.subagents ?? []),
            {
              agent: String(data.agent ?? "subagent"),
              status: (data.status === "completed" ? "completed" : "started") as
                | "started"
                | "completed",
              summary: String(data.summary ?? ""),
            },
          ];
          return { ...turn, subagents: next };
        }
        if (event === "tool_event") {
          const next = [
            ...(turn.tools ?? []),
            {
              tool: String(data.tool ?? "tool"),
              status: (data.status === "done" ? "done" : "running") as "running" | "done",
              args: data.args as Record<string, unknown> | undefined,
            },
          ];
          return { ...turn, tools: next };
        }
        if (event === "workspace_artifact") {
          return {
            ...turn,
            artifacts: [...(turn.artifacts ?? []), data as unknown as UIArtifact],
          };
        }
        if (event === "hitl_interrupt") {
          const item: PendingApprovalItem = {
            interrupt_id: String(data.interrupt_id ?? ""),
            thread_id: String(data.thread_id ?? threadId),
            agent_name: String(data.agent_name ?? "companion_crm_orchestrator"),
            tool_name: String(data.tool ?? "unknown_tool"),
            risk_tier: data.risk_tier === "tier_3" ? "tier_3" : "tier_2",
            args: (data.args as Record<string, unknown>) ?? {},
            allowed_decisions: (data.allowed_decisions as string[]) ?? [
              "approve",
              "edit",
              "reject",
            ],
          };
          return { ...turn, interrupts: [...(turn.interrupts ?? []), item] };
        }
        if (event === "done") {
          return { ...turn, streaming: false };
        }
        return turn;
      })
    );
  };

  const handleSendChat = async (message: string) => {
    setDrawerMode((prev) => (prev === "closed" ? "compact" : prev));
    const userTurnId = `u-${Date.now()}`;
    const assistantTurnId = `a-${Date.now() + 1}`;
    setTurns((prev) => [
      ...prev,
      { id: userTurnId, role: "user", content: message },
      { id: assistantTurnId, role: "assistant", content: "", streaming: true },
    ]);
    setStreaming(true);

    await api.streamChat(
      { thread_id: threadId, message, user_role: userRole },
      {
        onEvent: (event, data) => applySseEvent(assistantTurnId, event, data),
        onError: (err) => {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === assistantTurnId
                ? { ...t, content: `Error: ${err.message}`, streaming: false }
                : t
            )
          );
        },
      }
    );

    setStreaming(false);
    await loadCoreState();
    setRefreshKey((k) => k + 1);
  };

  const handleHitlDecision = async (
    item: PendingApprovalItem,
    decision: "approve" | "edit" | "reject",
    editedArgs?: Record<string, unknown>,
    feedback?: string
  ) => {
    const assistantTurnId = `resume-${Date.now()}`;
    setTurns((prev) => [
      ...prev,
      {
        id: assistantTurnId,
        role: "assistant",
        content: "",
        streaming: true,
      },
    ]);
    setStreaming(true);

    await api.resumeThread(
      item.thread_id,
      { decision, edited_args: editedArgs, feedback, user_role: userRole },
      {
        onEvent: (event, data) => applySseEvent(assistantTurnId, event, data),
        onError: (err) => {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === assistantTurnId
                ? { ...t, content: `Resume error: ${err.message}`, streaming: false }
                : t
            )
          );
        },
      }
    );

    setStreaming(false);
    setShowApprovals(false);
    await loadCoreState();
    setRefreshKey((k) => k + 1);
  };

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-slate-100">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-950/95 px-5 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-md shadow-indigo-600/30">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h1 className="text-sm font-semibold text-white">Companion CRM</h1>
            <p className="text-[11px] text-slate-400">Small B2B Agency • Proactive AI Harness</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-xs">
            {(["manager", "sales_rep"] as const).map((role) => (
              <button
                key={role}
                type="button"
                onClick={() => setUserRole(role)}
                className={`rounded-md px-2.5 py-1 capitalize transition ${
                  userRole === role
                    ? "bg-indigo-600 font-medium text-white"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {role.replace("_", " ")}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title={theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-slate-800 hover:text-white"
          >
            {theme === "dark" ? <Sun className="h-3.5 w-3.5 text-amber-300" /> : <Moon className="h-3.5 w-3.5 text-indigo-400" />}
            <span>{theme === "dark" ? "Light" : "Dark"}</span>
          </button>

          <button
            type="button"
            onClick={() =>
              setDrawerMode((prev) => (prev === "closed" ? "compact" : "closed"))
            }
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              drawerMode !== "closed"
                ? "border-indigo-500 bg-indigo-600 text-white shadow-sm shadow-indigo-600/30"
                : "border-indigo-500/40 bg-indigo-600/15 text-indigo-200 hover:bg-indigo-600/25"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Companion AI
          </button>

          <button
            type="button"
            onClick={() => setShowApprovals(true)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              approvals.length > 0
                ? "border-violet-500/60 bg-violet-600/20 text-violet-200 hover:bg-violet-600/30"
                : "border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            Approvals ({approvals.length})
          </button>

          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] ${
              health?.status === "ok"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/30 bg-rose-500/10 text-rose-300"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                health?.status === "ok" ? "bg-emerald-400" : "bg-rose-400"
              }`}
            />
            {health?.status === "ok" ? "Backend Online" : "Backend Offline"}
          </span>
        </div>
      </header>

      {/* Main Workspace */}
      <div className="flex flex-1 flex-col lg:flex-row">
        {/* Left Navigation Rail */}
        <aside className="flex gap-1 overflow-x-auto border-b border-slate-800 bg-slate-950 p-2 lg:w-52 lg:shrink-0 lg:flex-col lg:border-b-0 lg:border-r lg:p-3">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium transition ${
                activeTab === id
                  ? "bg-indigo-600/20 text-indigo-300"
                  : "text-slate-400 hover:bg-slate-900 hover:text-slate-100"
              }`}
            >
              <Icon className="h-4 w-4" />
              <span>{label}</span>
            </button>
          ))}
        </aside>

        {/* Full-Width Main CRM Workspace */}
        <main className="flex flex-1 flex-col gap-4 p-4 lg:p-5">
          <section className="flex-1">
            {activeTab === "command" ? (
              <CommandCenter
                snapshot={snapshot}
                briefing={briefing}
                loading={loadingBriefing}
                refreshKey={refreshKey}
                onRefresh={handleRefreshBriefing}
                onAccept={handleAcceptAction}
                onSnooze={handleSnoozeAction}
                onDismiss={handleDismissAction}
                onAskCompanion={handleSendChat}
                onCompleteActivity={handleCompleteActivity}
                onOpenApprovals={() => setShowApprovals(true)}
              />
            ) : (
              <Suspense
                fallback={
                  <div className="py-16 text-center text-xs text-slate-400">Loading view...</div>
                }
              >
                <CrmViews
                  tab={activeTab}
                  refreshKey={refreshKey}
                  onCompleteActivity={handleCompleteActivity}
                  onDataChanged={handleDataChanged}
                  onAskCompanion={handleSendChat}
                />
              </Suspense>
            )}
          </section>
        </main>
      </div>

      {/* Dual-Mode Slide-Over AI Companion Drawer (Compact ↔ Wide Split Canvas) */}
      {drawerMode !== "closed" && (
        <div className="fixed inset-0 z-40 flex justify-end">
          <div
            className="flex-1 bg-slate-950/40 backdrop-blur-[1px]"
            onClick={() => setDrawerMode("closed")}
          />
          <div
            className={`h-full transition-all duration-200 ${
              drawerMode === "wide" ? "w-[88vw] max-w-[1440px]" : "w-[420px] max-w-[95vw]"
            }`}
          >
            <Suspense
              fallback={
                <div className="flex h-full items-center justify-center bg-slate-900 text-xs text-slate-400">
                  Loading Companion AI...
                </div>
              }
            >
              <CompanionChat
                threadId={threadId}
                threads={threads}
                turns={turns}
                streaming={streaming}
                snapshot={snapshot}
                wide={drawerMode === "wide"}
                onToggleWide={() =>
                  setDrawerMode((prev) => (prev === "wide" ? "compact" : "wide"))
                }
                onClose={() => setDrawerMode("closed")}
                onSend={handleSendChat}
                onOpenApprovals={() => setShowApprovals(true)}
                onSelectThread={handleSelectThread}
                onNewThread={handleNewThread}
                onRefreshData={handleDataChanged}
              />
            </Suspense>
          </div>
        </div>
      )}

      {showApprovals && (
        <Suspense fallback={null}>
          <HitlApprovalModal
            approvals={approvals}
            busy={streaming}
            onClose={() => setShowApprovals(false)}
            onDecide={handleHitlDecision}
          />
        </Suspense>
      )}
    </div>
  );
}
