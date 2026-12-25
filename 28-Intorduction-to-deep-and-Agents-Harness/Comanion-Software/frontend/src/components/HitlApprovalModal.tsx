import { useState } from "react";
import { Check, Edit3, ShieldAlert, X } from "lucide-react";
import type { PendingApprovalItem } from "../api/types";

interface HitlApprovalModalProps {
  approvals: PendingApprovalItem[];
  busy: boolean;
  onClose: () => void;
  onDecide: (
    item: PendingApprovalItem,
    decision: "approve" | "edit" | "reject",
    editedArgs?: Record<string, unknown>,
    feedback?: string
  ) => void;
}

export function HitlApprovalModal({
  approvals,
  busy,
  onClose,
  onDecide,
}: HitlApprovalModalProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [argsDraft, setArgsDraft] = useState<string>("");
  const [feedback, setFeedback] = useState<string>("");
  const [jsonError, setJsonError] = useState<string | null>(null);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
      <div className="max-h-[85vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-violet-500/40 bg-slate-900 p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-5 w-5 text-violet-400" />
            <h2 className="text-base font-semibold text-white">
              Human-in-the-Loop Approval Queue ({approvals.length})
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {approvals.length === 0 ? (
          <p className="py-8 text-center text-sm text-slate-400">
            No paused Tier 2 or Tier 3 tool calls awaiting approval.
          </p>
        ) : (
          <div className="mt-4 space-y-4">
            {approvals.map((item) => {
              const isEditing = editingId === item.interrupt_id;
              return (
                <div
                  key={item.interrupt_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/70 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-semibold uppercase ${
                          item.risk_tier === "tier_3"
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {item.risk_tier === "tier_3" ? "Tier 3 Strict HITL" : "Tier 2 HITL"}
                      </span>
                      <code className="text-sm font-semibold text-white">{item.tool_name}</code>
                    </div>
                    <span className="text-xs text-slate-400">Thread: {item.thread_id}</span>
                  </div>

                  {isEditing ? (
                    <div className="mt-3">
                      <label className="text-xs text-slate-400">Edit JSON Arguments</label>
                      <textarea
                        value={argsDraft}
                        onChange={(e) => {
                          setArgsDraft(e.target.value);
                          setJsonError(null);
                        }}
                        rows={6}
                        className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 p-2.5 font-mono text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                      />
                      {jsonError && <p className="mt-1 text-xs text-rose-400">{jsonError}</p>}
                    </div>
                  ) : (
                    <pre className="mt-3 overflow-auto rounded-lg border border-slate-800 bg-slate-900 p-3 font-mono text-xs text-slate-200">
                      {JSON.stringify(item.args, null, 2)}
                    </pre>
                  )}

                  <input
                    type="text"
                    placeholder="Optional rejection reason / feedback..."
                    value={feedback}
                    onChange={(e) => setFeedback(e.target.value)}
                    className="mt-3 w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
                  />

                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onDecide(item, "approve")}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                    >
                      <Check className="h-3.5 w-3.5" /> Approve
                    </button>

                    {!isEditing ? (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => {
                          setEditingId(item.interrupt_id);
                          setArgsDraft(JSON.stringify(item.args, null, 2));
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                      >
                        <Edit3 className="h-3.5 w-3.5" /> Edit Args
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => {
                          try {
                            const parsed = JSON.parse(argsDraft) as Record<string, unknown>;
                            setEditingId(null);
                            onDecide(item, "edit", parsed);
                          } catch {
                            setJsonError("Invalid JSON payload.");
                          }
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-500 disabled:opacity-50"
                      >
                        <Check className="h-3.5 w-3.5" /> Save & Approve
                      </button>
                    )}

                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onDecide(item, "reject", undefined, feedback || undefined)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/25 disabled:opacity-50"
                    >
                      <X className="h-3.5 w-3.5" /> Reject
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
