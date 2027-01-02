import { useMemo, useState } from "react";
import {
  Check,
  CheckSquare,
  ChevronDown,
  Clock,
  FileText,
  Hourglass,
  Mail,
  MapPin,
  MessageSquare,
  Pencil,
  Phone,
  Plus,
  RefreshCw,
  Trash2,
  Users,
  Video,
} from "lucide-react";
import { api } from "../api/client";
import type { Activity, EmailDraft } from "../api/types";

interface ActivityTimelineProps {
  activities: Activity[];
  stageBadge?: string;
  emailDrafts?: EmailDraft[];
  onNewActivity: () => void;
  onComposeEmail?: () => void;
  onChanged: () => Promise<void> | void;
}

type TypeFilter = "all" | "meeting" | "call" | "task" | "site_visit" | "email";
type DateFilter = "any" | "today" | "week" | "overdue";
type StatusFilter = "all" | "planned" | "pending_review" | "completed" | "missed";

function formatDateLabel(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
}

function ActivityIcon({ type }: { type: string }) {
  if (type === "call") return <Phone className="h-3.5 w-3.5" />;
  if (type === "meeting") return <Video className="h-3.5 w-3.5" />;
  if (type === "task") return <CheckSquare className="h-3.5 w-3.5" />;
  if (type === "site_visit") return <MapPin className="h-3.5 w-3.5" />;
  if (type === "email") return <Mail className="h-3.5 w-3.5" />;
  return <FileText className="h-3.5 w-3.5" />;
}

export function ActivityTimeline({
  activities,
  stageBadge,
  emailDrafts,
  onNewActivity,
  onComposeEmail,
  onChanged,
}: ActivityTimelineProps) {
  const [typeFilter, setTypeFilter] = useState<TypeFilter>("all");
  const [dateFilter, setDateFilter] = useState<DateFilter>("any");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [emailOpen, setEmailOpen] = useState(true);

  // Per-card inline state
  const [drafts, setDrafts] = useState<Record<number, { outcome: string; summary: string }>>({});
  const [busyId, setBusyId] = useState<number | null>(null);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [editSummary, setEditSummary] = useState("");
  const [rescheduleCounts, setRescheduleCounts] = useState<Record<number, number>>({});
  const [commentsOpenId, setCommentsOpenId] = useState<number | null>(null);
  const [commentsMap, setCommentsMap] = useState<Record<number, string[]>>({});
  const [commentInput, setCommentInput] = useState("");
  const [showAllActivities, setShowAllActivities] = useState(false);

  const counts = useMemo(
    () => ({
      all: activities.length,
      meeting: activities.filter((a) => a.activity_type === "meeting").length,
      call: activities.filter((a) => a.activity_type === "call").length,
      task: activities.filter((a) => a.activity_type === "task" || a.activity_type === "note").length,
      site_visit: activities.filter((a) => a.activity_type === "site_visit").length,
      email: activities.filter((a) => a.activity_type === "email").length,
    }),
    [activities]
  );

  const filtered = useMemo(() => {
    const now = new Date();
    const todayStr = now.toISOString().slice(0, 10);
    const weekAgo = now.getTime() - 7 * 86400_000;

    return activities.filter((a) => {
      if (typeFilter !== "all") {
        if (typeFilter === "task") {
          if (a.activity_type !== "task" && a.activity_type !== "note") return false;
        } else if (a.activity_type !== typeFilter) {
          return false;
        }
      }
      if (statusFilter !== "all" && a.status !== statusFilter) return false;

      if (dateFilter === "today") {
        const ref = (a.due_at ?? a.created_at ?? "").slice(0, 10);
        if (ref !== todayStr) return false;
      } else if (dateFilter === "week") {
        const ts = new Date(a.due_at ?? a.created_at ?? 0).getTime();
        if (ts < weekAgo) return false;
      } else if (dateFilter === "overdue") {
        if (a.status !== "missed") {
          const dueTs = a.due_at ? new Date(a.due_at).getTime() : Infinity;
          if (!(dueTs < now.getTime() && a.status !== "completed")) return false;
        }
      }
      return true;
    });
  }, [activities, typeFilter, statusFilter, dateFilter]);

  const getDraft = (act: Activity) =>
    drafts[act.id] ?? { outcome: act.outcome ?? "", summary: act.summary ?? "" };

  const handleSaveDraft = async (act: Activity) => {
    const d = getDraft(act);
    setBusyId(act.id);
    try {
      await api.updateActivity(act.id, {
        outcome: d.outcome.trim() || undefined,
        summary: d.summary.trim() || act.summary,
      });
      await onChanged();
    } finally {
      setBusyId(null);
    }
  };

  const handleSubmitForReview = async (act: Activity) => {
    const d = getDraft(act);
    setBusyId(act.id);
    try {
      await api.updateActivity(act.id, {
        outcome: d.outcome.trim() || "Submitted for review",
        summary: d.summary.trim() || act.summary,
        status: "pending_review",
      });
      await onChanged();
    } finally {
      setBusyId(null);
    }
  };

  const handleMarkDone = async (act: Activity) => {
    const d = getDraft(act);
    setBusyId(act.id);
    try {
      const outcomeText = d.outcome.trim() || act.outcome || "Completed in Activity Timeline";
      await api.completeActivity(act.id, outcomeText);
      await onChanged();
    } finally {
      setBusyId(null);
    }
  };

  const handleReschedule = async (act: Activity) => {
    setBusyId(act.id);
    try {
      const base = act.due_at ? new Date(act.due_at) : new Date();
      const next = new Date(base.getTime() + 2 * 86400_000).toISOString();
      await api.updateActivity(act.id, { due_at: next, status: "planned" });
      setRescheduleCounts((prev) => ({ ...prev, [act.id]: (prev[act.id] ?? 0) + 1 }));
      await onChanged();
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (act: Activity) => {
    setBusyId(act.id);
    try {
      await api.deleteActivity(act.id);
      await onChanged();
    } finally {
      setBusyId(null);
    }
  };

  const handleSaveEdit = async (act: Activity) => {
    if (!editSummary.trim()) return;
    setBusyId(act.id);
    try {
      await api.updateActivity(act.id, { summary: editSummary.trim() });
      setEditingId(null);
      await onChanged();
    } finally {
      setBusyId(null);
    }
  };

  const handleAddComment = (actId: number) => {
    const text = commentInput.trim();
    if (!text) return;
    setCommentsMap((prev) => ({ ...prev, [actId]: [...(prev[actId] ?? []), text] }));
    setCommentInput("");
  };

  return (
    <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/80 p-4">
      {/* Header + Date & Status Filters */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-white">Activity</h3>
        <div className="flex flex-wrap items-center gap-1.5">
          <select
            aria-label="Filter activities by date"
            value={dateFilter}
            onChange={(e) => setDateFilter(e.target.value as DateFilter)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
          >
            <option value="any">Any Date</option>
            <option value="today">Today</option>
            <option value="week">Last 7 Days</option>
            <option value="overdue">Overdue</option>
          </select>

          <select
            aria-label="Filter activities by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
          >
            <option value="all">Status: All</option>
            <option value="planned">Status: Active</option>
            <option value="pending_review">Status: Pending Review</option>
            <option value="completed">Status: Completed</option>
            <option value="missed">Status: Missed</option>
          </select>
        </div>
      </div>

      {/* Filter Pills with Counts (All, Meeting, Call, Task, Site Visit, Email) */}
      <div className="flex flex-wrap gap-1.5">
        {(
          [
            ["all", `All (${counts.all})`],
            ["meeting", `Meeting (${counts.meeting})`],
            ["call", `Call (${counts.call})`],
            ["task", `Task (${counts.task})`],
            ["site_visit", `Site Visit (${counts.site_visit})`],
            ["email", `Email (${counts.email})`],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTypeFilter(key)}
            className={`rounded-md border px-2 py-1 text-[11px] font-medium transition ${
              typeFilter === key
                ? "border-indigo-500 bg-indigo-600 text-white"
                : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-700"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Activity History Toolbar */}
      <div className="flex items-center justify-between border-t border-slate-800 pt-3">
        <span className="text-xs font-semibold text-white">Activity History</span>
        <button
          type="button"
          onClick={onNewActivity}
          className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-800"
        >
          <Plus className="h-3 w-3" /> New
        </button>
      </div>

      {/* Optional Email Conversations Box */}
      {emailDrafts && (
        <div className="rounded-lg border border-slate-800 bg-slate-950/60">
          <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2">
            <button
              type="button"
              onClick={() => setEmailOpen((v) => !v)}
              className="flex items-center gap-1.5 text-xs font-semibold text-white"
            >
              <ChevronDown className={`h-3.5 w-3.5 transition ${emailOpen ? "" : "-rotate-90"}`} />
              Email Conversations ({emailDrafts.length})
            </button>
            {onComposeEmail && (
              <button
                type="button"
                onClick={onComposeEmail}
                className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-500/50 hover:text-white"
              >
                <Mail className="h-3 w-3" /> Compose Email
              </button>
            )}
          </div>
          {emailOpen && (
            <div className="p-3">
              {emailDrafts.length === 0 ? (
                <p className="py-2 text-center text-[11px] text-slate-500">
                  No email conversations yet.
                </p>
              ) : (
                <div className="space-y-2">
                  {emailDrafts.map((ed) => (
                    <div
                      key={ed.id}
                      className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 text-[11px]"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-white">{ed.subject}</span>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-slate-300">
                          {ed.status}
                        </span>
                      </div>
                      <p className="mt-1 line-clamp-2 text-slate-400">{ed.body}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Vertical Timeline Cards */}
      <div className="relative space-y-3 pl-6">
        <div className="absolute bottom-2 left-2.5 top-2 w-px bg-slate-800" />
        {filtered.length === 0 ? (
          <p className="py-4 text-center text-xs text-slate-500">
            No activities match the current filter.
          </p>
        ) : (
          (showAllActivities ? filtered : filtered.slice(0, 5)).map((act) => {
            const draft = getDraft(act);
            const isDone = act.status === "completed";
            const isPendingReview = act.status === "pending_review";
            const outcomeFilled = Boolean(draft.outcome.trim());
            const comments = commentsMap[act.id] ?? [];
            const reschedules = rescheduleCounts[act.id] ?? 0;

            return (
              <div key={act.id} className="relative">
                <span
                  className={`absolute -left-6 top-3 flex h-5 w-5 items-center justify-center rounded-full border ${
                    isDone
                      ? "border-emerald-500/50 bg-emerald-500/20 text-emerald-300"
                      : isPendingReview
                        ? "border-sky-500/50 bg-sky-500/20 text-sky-300"
                        : act.status === "missed"
                          ? "border-rose-500/50 bg-rose-500/20 text-rose-300"
                          : "border-indigo-500/50 bg-indigo-500/20 text-indigo-300"
                  }`}
                >
                  <ActivityIcon type={act.activity_type} />
                </span>

                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
                  {/* Top Row: Status + Type + Stage + Action Icons (Edit / Delete / Comments) */}
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          isDone
                            ? "bg-emerald-500/15 text-emerald-300"
                            : isPendingReview
                              ? "bg-sky-500/20 text-sky-300"
                              : act.status === "missed"
                                ? "bg-rose-500/15 text-rose-300"
                                : "bg-indigo-500/15 text-indigo-300"
                        }`}
                      >
                        ●{" "}
                        {isDone
                          ? "Completed"
                          : isPendingReview
                            ? "Pending Review"
                            : act.status === "missed"
                              ? "Missed"
                              : "Active"}
                      </span>
                      <span className="font-semibold capitalize text-white">
                        {act.activity_type.replace("_", " ")}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {stageBadge ?? `${act.entity_type} #${act.entity_id}`}
                      </span>
                    </div>

                    <div className="flex items-center gap-1 text-slate-400">
                      <button
                        type="button"
                        title="Edit activity"
                        onClick={() => {
                          setEditingId(editingId === act.id ? null : act.id);
                          setEditSummary(act.summary);
                        }}
                        className="rounded p-1 hover:bg-slate-800 hover:text-white"
                      >
                        <Pencil className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        title="Delete activity"
                        disabled={busyId === act.id}
                        onClick={() => void handleDelete(act)}
                        className="rounded p-1 hover:bg-slate-800 hover:text-rose-300 disabled:opacity-40"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        title="Comments"
                        onClick={() =>
                          setCommentsOpenId(commentsOpenId === act.id ? null : act.id)
                        }
                        className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[10px] hover:bg-slate-800 hover:text-white"
                      >
                        <MessageSquare className="h-3 w-3" />
                        {comments.length > 0 && <span>{comments.length}</span>}
                      </button>
                    </div>
                  </div>

                  {/* Metadata Row: Owner, Due Date, Rescheduled badge */}
                  <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Users className="h-3 w-3" /> {act.created_by}
                    </span>
                    <span className="inline-flex items-center gap-1 text-slate-500">
                      • <Clock className="h-3 w-3" /> Due: {formatDateLabel(act.due_at ?? act.created_at)}
                    </span>
                    {!isDone && (
                      <button
                        type="button"
                        disabled={busyId === act.id}
                        onClick={() => void handleReschedule(act)}
                        className="inline-flex items-center gap-1 text-[10px] text-amber-300 hover:text-amber-200"
                      >
                        <RefreshCw className="h-2.5 w-2.5" />
                        {reschedules > 0 ? `Rescheduled ×${reschedules}` : "Reschedule"}
                      </button>
                    )}
                  </div>

                  {/* Summary Block or Inline Edit */}
                  {editingId === act.id ? (
                    <div className="mt-2 flex gap-1.5">
                      <input
                        value={editSummary}
                        onChange={(e) => setEditSummary(e.target.value)}
                        className="flex-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => void handleSaveEdit(act)}
                        className="rounded-md bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
                      >
                        Save
                      </button>
                    </div>
                  ) : (
                    <div className="mt-2 rounded-lg bg-slate-900/90 px-2.5 py-2 text-slate-200">
                      {act.summary}
                    </div>
                  )}

                  {/* Inline Comments Thread */}
                  {commentsOpenId === act.id && (
                    <div className="mt-2 space-y-1.5 rounded-lg border border-slate-800 bg-slate-900/70 p-2">
                      {comments.map((c, idx) => (
                        <div key={idx} className="text-[11px] text-slate-300">
                          • {c}
                        </div>
                      ))}
                      <div className="flex gap-1.5">
                        <input
                          value={commentInput}
                          onChange={(e) => setCommentInput(e.target.value)}
                          placeholder="Add a comment..."
                          className="flex-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-white"
                        />
                        <button
                          type="button"
                          onClick={() => handleAddComment(act.id)}
                          className="rounded bg-slate-800 px-2 py-1 text-[10px] font-medium text-white hover:bg-slate-700"
                        >
                          Post
                        </button>
                      </div>
                    </div>
                  )}

                  {/* State-Specific Body: Completed | Pending Review | Active Outcome & Summary */}
                  {isDone ? (
                    <div className="mt-2.5 rounded-lg border border-emerald-500/30 bg-emerald-950/30 p-2.5 text-[11px] text-emerald-100">
                      <div className="font-semibold text-emerald-300">Outcome</div>
                      <p className="mt-0.5 text-slate-200">{act.outcome || "Marked completed."}</p>
                      {act.completed_at && (
                        <div className="mt-1.5 text-[10px] text-emerald-300/70">
                          Completed {formatDateLabel(act.completed_at)}
                        </div>
                      )}
                    </div>
                  ) : isPendingReview ? (
                    <div className="mt-2.5 rounded-lg border border-sky-500/40 bg-sky-950/40 p-2.5 text-[11px] text-sky-100">
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1 font-semibold text-sky-300">
                          <Hourglass className="h-3 w-3" /> Awaiting approval
                        </span>
                        <button
                          type="button"
                          disabled={busyId === act.id}
                          onClick={() => void handleMarkDone(act)}
                          className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-emerald-500"
                        >
                          <Check className="h-3 w-3" /> Approve &amp; Done
                        </button>
                      </div>
                      <p className="mt-1.5 text-slate-200">
                        <span className="font-semibold text-sky-200">Outcome: </span>
                        {act.outcome || "Pending review"}
                      </p>
                      <p className="mt-1 text-slate-300">
                        <span className="font-semibold text-sky-200">Summary: </span>
                        {act.summary}
                      </p>
                    </div>
                  ) : (
                    <div className="mt-2.5 space-y-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
                      <div className="text-[11px] font-semibold text-slate-300">
                        Outcome &amp; Summary
                      </div>
                      <input
                        type="text"
                        value={draft.outcome}
                        onChange={(e) =>
                          setDrafts((prev) => ({
                            ...prev,
                            [act.id]: { ...draft, outcome: e.target.value },
                          }))
                        }
                        placeholder="Outcome * (Required to unlock next steps)"
                        className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-[11px] text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
                      />
                      <textarea
                        rows={2}
                        value={draft.summary}
                        onChange={(e) =>
                          setDrafts((prev) => ({
                            ...prev,
                            [act.id]: { ...draft, summary: e.target.value },
                          }))
                        }
                        placeholder="Summary * (Required to unlock next steps)"
                        className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-[11px] text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
                      />
                      <div className="flex flex-wrap items-center gap-1.5 pt-1">
                        <button
                          type="button"
                          disabled={busyId === act.id}
                          onClick={() => void handleSaveDraft(act)}
                          className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40"
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          disabled={!outcomeFilled || busyId === act.id}
                          onClick={() => void handleSubmitForReview(act)}
                          title={
                            outcomeFilled
                              ? "Submit outcome for manager review"
                              : "Fill Outcome first"
                          }
                          className="rounded-md border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
                        >
                          Submit Review
                        </button>
                        <button
                          type="button"
                          disabled={!outcomeFilled}
                          title={
                            outcomeFilled
                              ? "Schedule next activity"
                              : "Fill Outcome to unlock next steps"
                          }
                          onClick={onNewActivity}
                          className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                        >
                          + Next Activity
                        </button>
                        <button
                          type="button"
                          disabled={busyId === act.id}
                          onClick={() => void handleMarkDone(act)}
                          className="inline-flex items-center gap-1 rounded-md bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                        >
                          <Check className="h-3 w-3" />
                          {busyId === act.id ? "Saving..." : "Mark Done"}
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

      {filtered.length > 5 && (
        <div className="flex justify-center pt-1">
          <button
            type="button"
            onClick={() => setShowAllActivities((v) => !v)}
            className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-1 text-[11px] font-medium text-slate-300 hover:text-white"
          >
            {showAllActivities ? "Show fewer" : `Show all ${filtered.length} activities`}
          </button>
        </div>
      )}
    </div>
  );
}
