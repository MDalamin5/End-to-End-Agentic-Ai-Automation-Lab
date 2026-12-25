import {
  CheckCircle2,
  Clock,
  RefreshCw,
  Sparkles,
  ThumbsUp,
  Timer,
  X,
  AlertCircle,
} from "lucide-react";
import type { ActionRecommendation, CompanionBriefing } from "../api/types";

interface CommandCenterProps {
  briefing: CompanionBriefing | null;
  loading: boolean;
  onRefresh: () => void;
  onAccept: (id: number) => void;
  onSnooze: (id: number) => void;
  onDismiss: (id: number) => void;
  onAskCompanion: (prompt: string) => void;
  onCompleteActivity: (id: number) => void;
}

function priorityStyle(priority: ActionRecommendation["priority"]): string {
  switch (priority) {
    case "critical":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    case "high":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    default:
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
  }
}

function RecommendationCard({
  rec,
  featured,
  onAccept,
  onSnooze,
  onDismiss,
  onAskCompanion,
}: {
  rec: ActionRecommendation;
  featured?: boolean;
  onAccept: (id: number) => void;
  onSnooze: (id: number) => void;
  onDismiss: (id: number) => void;
  onAskCompanion: (prompt: string) => void;
}) {
  return (
    <div
      className={`rounded-xl border p-4 transition ${
        featured
          ? "border-indigo-500/50 bg-gradient-to-br from-indigo-950/60 via-slate-900 to-slate-900 shadow-lg shadow-indigo-950/40"
          : "border-slate-800 bg-slate-900/75 hover:border-slate-700"
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          {featured && (
            <span className="inline-flex items-center gap-1 rounded-full bg-indigo-500/20 px-2.5 py-0.5 text-xs font-medium text-indigo-300">
              <Sparkles className="h-3 w-3" /> DO NOW
            </span>
          )}
          <span
            className={`rounded-full border px-2 py-0.5 text-[11px] font-medium uppercase ${priorityStyle(
              rec.priority
            )}`}
          >
            {rec.priority}
          </span>
          <span className="text-xs text-slate-400">
            {rec.entity_type} #{rec.entity_id} • {rec.action_type}
          </span>
        </div>
      </div>

      <h3 className={`mt-2 font-semibold text-white ${featured ? "text-base" : "text-sm"}`}>
        {rec.title}
      </h3>
      <p className="mt-1 text-xs leading-relaxed text-slate-300">{rec.rationale}</p>

      {rec.coaching_notes && (
        <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs text-slate-300">
          <span className="font-medium text-indigo-300">Coaching: </span>
          {rec.coaching_notes}
        </div>
      )}

      {rec.recommended_offer && rec.recommended_offer !== "None needed" && (
        <div className="mt-2 rounded-lg border border-emerald-500/20 bg-emerald-950/20 p-2.5 text-xs text-emerald-200">
          <span className="font-medium text-emerald-300">Offer Lever: </span>
          {rec.recommended_offer}
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => onAccept(rec.id)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
        >
          <ThumbsUp className="h-3.5 w-3.5" /> Accept & Schedule
        </button>
        <button
          type="button"
          onClick={() =>
            onAskCompanion(
              `Prepare a concise call brief and follow-up email draft for: "${rec.title}" (${rec.entity_type} #${rec.entity_id}).`
            )
          }
          className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/20"
        >
          <Sparkles className="h-3.5 w-3.5" /> Coach Me
        </button>
        <button
          type="button"
          onClick={() => onSnooze(rec.id)}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
        >
          <Timer className="h-3.5 w-3.5" /> Tomorrow
        </button>
        <button
          type="button"
          onClick={() => onDismiss(rec.id)}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-800 px-2 py-1.5 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
        >
          <X className="h-3.5 w-3.5" /> Dismiss
        </button>
      </div>
    </div>
  );
}

export function CommandCenter({
  briefing,
  loading,
  onRefresh,
  onAccept,
  onSnooze,
  onDismiss,
  onAskCompanion,
  onCompleteActivity,
}: CommandCenterProps) {
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold text-white">Proactive Daily Command Center</h2>
          <p className="text-xs text-slate-400">
            Live priorities from missed activities, stalled proposals, and retainer churn signals.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Recommendations
        </button>
      </div>

      {/* Do Now Hero */}
      {briefing?.do_now ? (
        <RecommendationCard
          rec={briefing.do_now}
          featured
          onAccept={onAccept}
          onSnooze={onSnooze}
          onDismiss={onDismiss}
          onAskCompanion={onAskCompanion}
        />
      ) : (
        <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-6 text-center">
          <p className="text-sm text-slate-300">No active recommendations queued yet.</p>
          <button
            type="button"
            onClick={onRefresh}
            className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            <Sparkles className="h-3.5 w-3.5" /> Generate Do Now / Today / Tomorrow Plan
          </button>
        </div>
      )}

      {/* Completed vs Missed Strip */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-medium text-emerald-300">
              <CheckCircle2 className="h-4 w-4" /> Completed Today (
              {briefing?.completed_today_count ?? 0})
            </h3>
          </div>
          <ul className="mt-3 space-y-2">
            {(briefing?.completed_today ?? []).map((act) => (
              <li
                key={act.id}
                className="rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
              >
                <div className="font-medium text-slate-200">{act.summary}</div>
                <div className="mt-0.5 text-slate-400">
                  {act.activity_type} • {act.entity_type} #{act.entity_id}
                  {act.outcome ? ` — ${act.outcome}` : ""}
                </div>
              </li>
            ))}
            {!briefing?.completed_today?.length && (
              <li className="text-xs text-slate-500">No activities completed yet today.</li>
            )}
          </ul>
        </div>

        <div className="rounded-xl border border-rose-500/20 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-medium text-rose-300">
              <AlertCircle className="h-4 w-4" /> Missed / Overdue (
              {briefing?.missed_overdue_count ?? 0})
            </h3>
          </div>
          <ul className="mt-3 space-y-2">
            {(briefing?.missed_overdue ?? []).map((act) => (
              <li
                key={act.id}
                className="flex items-start justify-between gap-2 rounded-lg border border-rose-500/20 bg-rose-950/20 px-3 py-2 text-xs"
              >
                <div>
                  <div className="font-medium text-slate-100">{act.summary}</div>
                  <div className="mt-0.5 text-rose-300/80">
                    {act.activity_type} • {act.entity_type} #{act.entity_id}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onCompleteActivity(act.id)}
                  className="shrink-0 rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25"
                >
                  Mark Done
                </button>
              </li>
            ))}
            {!briefing?.missed_overdue?.length && (
              <li className="text-xs text-slate-500">Zero missed activities. Great streak!</li>
            )}
          </ul>
        </div>
      </div>

      {/* Today Queue & Tomorrow Plan */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="space-y-3">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <Clock className="h-4 w-4 text-amber-400" /> Today&apos;s Queue (
            {briefing?.today_queue.length ?? 0})
          </h3>
          {(briefing?.today_queue ?? []).map((rec) => (
            <RecommendationCard
              key={rec.id}
              rec={rec}
              onAccept={onAccept}
              onSnooze={onSnooze}
              onDismiss={onDismiss}
              onAskCompanion={onAskCompanion}
            />
          ))}
          {!briefing?.today_queue?.length && (
            <p className="text-xs text-slate-500">No additional items queued for today.</p>
          )}
        </div>

        <div className="space-y-3">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <Timer className="h-4 w-4 text-sky-400" /> Tomorrow&apos;s Plan (
            {briefing?.tomorrow_plan.length ?? 0})
          </h3>
          {(briefing?.tomorrow_plan ?? []).map((rec) => (
            <RecommendationCard
              key={rec.id}
              rec={rec}
              onAccept={onAccept}
              onSnooze={onSnooze}
              onDismiss={onDismiss}
              onAskCompanion={onAskCompanion}
            />
          ))}
          {!briefing?.tomorrow_plan?.length && (
            <p className="text-xs text-slate-500">No items scheduled for tomorrow yet.</p>
          )}
        </div>
      </div>
    </div>
  );
}
