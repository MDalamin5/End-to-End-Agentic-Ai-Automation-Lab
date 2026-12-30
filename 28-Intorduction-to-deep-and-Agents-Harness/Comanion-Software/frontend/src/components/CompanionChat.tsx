import { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  History,
  LayoutGrid,
  ListTodo,
  Maximize2,
  Minimize2,
  Plus,
  Send,
  ShieldAlert,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import type { ChatTurn, CrmSnapshot, ThreadSummary, UIArtifact } from "../api/types";
import { ArtifactCard } from "./ArtifactCard";
import { CompanionDetailsPane } from "./CompanionDetailsPane";

interface CompanionChatProps {
  threadId: string;
  threads: ThreadSummary[];
  turns: ChatTurn[];
  streaming: boolean;
  snapshot?: CrmSnapshot | null;
  wide?: boolean;
  onToggleWide?: () => void;
  onClose?: () => void;
  onSend: (message: string) => void;
  onOpenApprovals: () => void;
  onSelectThread: (threadId: string) => void;
  onNewThread: () => void;
  onRefreshData?: () => void;
}

const QUICK_PROMPTS = [
  "Brief me on what to do right now",
  "Audit stalled proposals and suggest offers",
  "Check retainer churn risk across urgent tickets",
  "Generate a weighted revenue forecast with pipeline charts",
];

function stripArtifactBlocks(text: string): string {
  return text.replace(/```ui_artifact[\s\S]*?```/g, "").trim();
}

function artifactRowSummary(artifact: UIArtifact): string {
  const rows = artifact.data?.rows;
  if (Array.isArray(rows)) return `${rows.length} rows`;
  const items = artifact.data?.items ?? artifact.data?.actions;
  if (Array.isArray(items)) return `${items.length} items`;
  return artifact.type.replace("_", " ");
}

export function CompanionChat({
  threadId,
  threads,
  turns,
  streaming,
  snapshot = null,
  wide = false,
  onToggleWide,
  onClose,
  onSend,
  onOpenApprovals,
  onSelectThread,
  onNewThread,
  onRefreshData,
}: CompanionChatProps) {
  const [input, setInput] = useState("");
  const [showHistory, setShowHistory] = useState(false);
  const [showQuickActions, setShowQuickActions] = useState(false);
  const [activeArtifactIdx, setActiveArtifactIdx] = useState(0);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  // Flatten all artifacts across the current thread for the Right DETAILS pane
  const allArtifacts = useMemo<UIArtifact[]>(() => {
    const list: UIArtifact[] = [];
    for (const turn of turns) {
      if (turn.artifacts && turn.artifacts.length > 0) {
        list.push(...turn.artifacts);
      }
    }
    return list;
  }, [turns]);

  // Auto-focus the newest artifact when it streams in
  useEffect(() => {
    if (allArtifacts.length > 0) {
      setActiveArtifactIdx(allArtifacts.length - 1);
    }
  }, [allArtifacts.length]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el && typeof el.scrollTo === "function") {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    }
  }, [turns]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || streaming) return;
    setInput("");
    setShowQuickActions(false);
    onSend(trimmed);
  };

  // Track artifact global indices across turns
  let runningArtifactCursor = 0;

  return (
    <div className="flex h-full flex-col overflow-hidden border-l border-slate-800 bg-slate-900 shadow-2xl">
      {/* Shared Meghna-style Header */}
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 bg-slate-950 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm shadow-indigo-600/30">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <h2 className="text-sm font-bold text-white">Companion</h2>
              <span className="rounded bg-indigo-600 px-1.5 py-0.5 text-[9px] font-bold uppercase text-white">
                AI
              </span>
            </div>
            <p className="text-[11px] text-slate-400">Your B2B Agency CRM assistant</p>
          </div>
        </div>

        <div className="flex items-center gap-1">
          {streaming && (
            <span className="mr-1 inline-flex items-center gap-1 rounded-full bg-indigo-500/20 px-2 py-0.5 text-[11px] text-indigo-300">
              <Sparkles className="h-3 w-3 animate-pulse" /> Thinking
            </span>
          )}
          <button
            type="button"
            onClick={() => setShowHistory((v) => !v)}
            disabled={streaming}
            title="Thread History"
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1.5 text-[11px] transition disabled:opacity-50 ${
              showHistory
                ? "border-indigo-500/50 bg-indigo-600/20 text-indigo-200"
                : "border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            <History className="h-3.5 w-3.5" />
            <span>{threads.length}</span>
          </button>

          {onToggleWide && (
            <button
              type="button"
              onClick={onToggleWide}
              title={wide ? "Compact view" : "Wide view"}
              className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              {wide ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              setShowHistory(false);
              onNewThread();
            }}
            disabled={streaming}
            title="New Thread"
            className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-white disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              title="Close Companion"
              className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Main Body: Compact Single Rail OR Wide Split Canvas */}
      <div className="flex min-h-0 flex-1">
        {/* LEFT PANE: Concise Chat Rail */}
        <div
          className={`flex min-h-0 flex-col bg-slate-900/95 ${
            wide ? "w-[360px] shrink-0 border-r border-slate-800 lg:w-[400px]" : "flex-1"
          }`}
        >
          {/* Thread History Dropdown */}
          {showHistory && (
            <div className="border-b border-slate-800 bg-slate-950/95 p-3">
              <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-slate-300">
                <span>Recent Threads</span>
                <button
                  type="button"
                  onClick={() => setShowHistory(false)}
                  className="text-slate-500 hover:text-slate-300"
                >
                  Close
                </button>
              </div>
              {threads.length === 0 ? (
                <p className="text-[11px] text-slate-500">
                  No saved threads yet. Send a message to start.
                </p>
              ) : (
                <div className="max-h-44 space-y-1.5 overflow-y-auto">
                  {threads.map((t) => (
                    <button
                      key={t.thread_id}
                      type="button"
                      onClick={() => {
                        setShowHistory(false);
                        onSelectThread(t.thread_id);
                      }}
                      className={`flex w-full items-start justify-between gap-2 rounded-lg border px-2.5 py-2 text-left text-[11px] transition ${
                        t.thread_id === threadId
                          ? "border-indigo-500/50 bg-indigo-600/15 text-white"
                          : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="truncate font-medium">
                          {t.last_message_preview || t.thread_id}
                        </div>
                        <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                          {t.thread_id} • {t.message_count} msgs
                        </div>
                      </div>
                      {t.has_pending_interrupt && (
                        <span className="shrink-0 rounded bg-violet-500/20 px-1.5 py-0.5 text-[10px] font-medium text-violet-300">
                          HITL
                        </span>
                      )}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Chat Messages */}
          <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto p-4">
            {turns.length === 0 ? (
              <div className="space-y-3 py-4">
                <p className="text-xs leading-relaxed text-slate-400">
                  Ask your Companion to brief your day, audit stalled proposals, check churn risk,
                  or open <span className="font-semibold text-indigo-300">Wide view</span> for live
                  analytical charts and tables.
                </p>
                <div className="space-y-1.5">
                  {QUICK_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => onSend(prompt)}
                      className="block w-full rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left text-xs text-slate-300 transition hover:border-indigo-500/40 hover:bg-slate-900 hover:text-white"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              turns.map((turn) => {
                const turnArtifacts = turn.artifacts ?? [];
                const startIdx = runningArtifactCursor;
                runningArtifactCursor += turnArtifacts.length;

                return (
                  <div
                    key={turn.id}
                    className={`flex flex-col ${turn.role === "user" ? "items-end" : "items-start"}`}
                  >
                    <div
                      className={`max-w-[95%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed ${
                        turn.role === "user"
                          ? "bg-indigo-600/90 text-white"
                          : "border border-slate-800 bg-slate-950/80 text-slate-200"
                      }`}
                    >
                      {/* Live Plan Todos */}
                      {turn.todos && turn.todos.length > 0 && (
                        <div className="mb-2.5 rounded-lg border border-slate-800 bg-slate-900/80 p-2">
                          <div className="mb-1 flex items-center gap-1 text-[11px] font-medium text-indigo-300">
                            <ListTodo className="h-3.5 w-3.5" /> Execution Plan
                          </div>
                          <ul className="space-y-1">
                            {turn.todos.map((todo, idx) => (
                              <li
                                key={todo.id ?? idx}
                                className="flex items-center gap-1.5 text-[11px] text-slate-300"
                              >
                                <CheckCircle2
                                  className={`h-3 w-3 shrink-0 ${
                                    todo.status === "completed"
                                      ? "text-emerald-400"
                                      : "text-slate-600"
                                  }`}
                                />
                                <span>{todo.title ?? todo.content ?? "Step"}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {/* Subagent & Tool Pills */}
                      {((turn.subagents && turn.subagents.length > 0) ||
                        (turn.tools && turn.tools.length > 0)) && (
                        <div className="mb-2 flex flex-wrap gap-1.5">
                          {(turn.subagents ?? []).map((sa, idx) => (
                            <span
                              key={`sa-${idx}`}
                              className="inline-flex items-center gap-1 rounded-md border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[10px] text-indigo-300"
                            >
                              <Cpu className="h-3 w-3" /> {sa.agent} ({sa.status})
                            </span>
                          ))}
                          {(turn.tools ?? []).map((t, idx) => (
                            <span
                              key={`tool-${idx}`}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300"
                            >
                              <Wrench className="h-3 w-3 text-slate-400" /> {t.tool} ({t.status})
                            </span>
                          ))}
                        </div>
                      )}

                      {/* Concise Message Text */}
                      <div className="whitespace-pre-wrap">
                        {stripArtifactBlocks(turn.content) ||
                          (turn.streaming ? "Working on your request..." : "")}
                      </div>

                      {/* Artifacts: Pointer Card in Wide View, or Compact Card + Wide View button in Compact View */}
                      {turnArtifacts.map((artifact, localIdx) => {
                        const globalIdx = startIdx + localIdx;
                        const isSelected = wide && activeArtifactIdx === globalIdx;

                        if (wide) {
                          return (
                            <button
                              key={globalIdx}
                              type="button"
                              onClick={() => setActiveArtifactIdx(globalIdx)}
                              className={`mt-2.5 flex w-full items-center gap-2.5 rounded-xl border p-2.5 text-left transition ${
                                isSelected
                                  ? "border-indigo-500 bg-indigo-500/10 text-white"
                                  : "border-slate-800 bg-slate-900/80 text-slate-300 hover:border-slate-700"
                              }`}
                            >
                              <LayoutGrid className="h-4 w-4 shrink-0 text-indigo-400" />
                              <div className="min-w-0 flex-1">
                                <div className="truncate text-xs font-semibold text-white">
                                  {artifact.title}
                                </div>
                                <div className="text-[10px] text-slate-400">
                                  {artifactRowSummary(artifact)} · shown on the right
                                </div>
                              </div>
                            </button>
                          );
                        }

                        return (
                          <div key={globalIdx}>
                            <ArtifactCard artifact={artifact} onAskCompanion={onSend} />
                            {onToggleWide && (
                              <div className="mt-1.5 flex justify-end">
                                <button
                                  type="button"
                                  onClick={() => {
                                    setActiveArtifactIdx(globalIdx);
                                    onToggleWide();
                                  }}
                                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-300 hover:text-indigo-200"
                                >
                                  <Maximize2 className="h-3 w-3" /> Wide view
                                </button>
                              </div>
                            )}
                          </div>
                        );
                      })}

                      {/* Inline HITL Interrupt Banner */}
                      {turn.interrupts && turn.interrupts.length > 0 && (
                        <div className="mt-2.5 rounded-xl border border-violet-500/50 bg-violet-950/50 p-3">
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex items-center gap-1.5 text-xs font-semibold text-violet-200">
                              <ShieldAlert className="h-4 w-4 text-violet-300" />
                              Approval Required ({turn.interrupts.length})
                            </span>
                            <button
                              type="button"
                              onClick={onOpenApprovals}
                              className="rounded-md bg-violet-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-violet-500"
                            >
                              Review &amp; Decide
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Quick Actions + Composer Footer */}
          <div className="border-t border-slate-800 bg-slate-950/80 p-3">
            {showQuickActions && (
              <div className="mb-2 space-y-1 rounded-xl border border-slate-800 bg-slate-900 p-2">
                {QUICK_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => {
                      setShowQuickActions(false);
                      onSend(prompt);
                    }}
                    className="block w-full rounded-lg px-2.5 py-1.5 text-left text-[11px] text-slate-300 hover:bg-slate-800 hover:text-white"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}

            <div className="mb-2 flex items-center justify-between">
              <button
                type="button"
                onClick={() => setShowQuickActions((v) => !v)}
                className="text-[11px] font-medium text-indigo-300 underline decoration-indigo-500/40 underline-offset-2 hover:text-indigo-200"
              >
                Quick actions
              </button>
              {!wide && onToggleWide && (
                <button
                  type="button"
                  onClick={onToggleWide}
                  className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-indigo-300"
                >
                  <Maximize2 className="h-3 w-3" /> Wide view
                </button>
              )}
            </div>

            <form onSubmit={handleSubmit} className="flex items-center gap-2">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                disabled={streaming}
                placeholder="Message Companion..."
                className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={streaming || !input.trim()}
                className="inline-flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40"
              >
                <Send className="h-3.5 w-3.5" />
              </button>
            </form>
          </div>
        </div>

        {/* RIGHT PANE: Full Analytical DETAILS Canvas (shown in Wide View) */}
        {wide && (
          <div className="min-w-0 flex-1">
            <CompanionDetailsPane
              artifacts={allArtifacts}
              activeIndex={activeArtifactIdx}
              snapshot={snapshot}
              onSelectIndex={setActiveArtifactIdx}
              onAskCompanion={onSend}
              onRefresh={onRefreshData}
            />
          </div>
        )}
      </div>
    </div>
  );
}
