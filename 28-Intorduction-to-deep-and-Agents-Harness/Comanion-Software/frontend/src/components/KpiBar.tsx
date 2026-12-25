import { AlertTriangle, DollarSign, Flame, ShieldAlert, TrendingUp } from "lucide-react";
import type { CrmSnapshot } from "../api/types";

interface KpiBarProps {
  snapshot: CrmSnapshot | null;
  onOpenApprovals: () => void;
}

function money(n: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(n);
}

export function KpiBar({ snapshot, onOpenApprovals }: KpiBarProps) {
  if (!snapshot) {
    return (
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        {Array.from({ length: 5 }).map((_, idx) => (
          <div key={idx} className="h-20 animate-pulse rounded-xl border border-slate-800 bg-slate-900/60" />
        ))}
      </div>
    );
  }

  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Open Pipeline</span>
          <DollarSign className="h-4 w-4 text-emerald-400" />
        </div>
        <div className="mt-1.5 text-xl font-semibold text-white">
          {money(snapshot.open_pipeline_value)}
        </div>
        <div className="text-xs text-slate-400">{snapshot.open_deals_count} active deals</div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Weighted / MRR</span>
          <TrendingUp className="h-4 w-4 text-sky-400" />
        </div>
        <div className="mt-1.5 text-xl font-semibold text-white">
          {money(snapshot.weighted_pipeline_value)}
        </div>
        <div className="text-xs text-sky-300/90">MRR: {money(snapshot.retainer_mrr)}/mo</div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Stale Deals</span>
          <Flame className="h-4 w-4 text-amber-400" />
        </div>
        <div className="mt-1.5 text-xl font-semibold text-amber-300">
          {snapshot.stale_deals_count}
        </div>
        <div className="text-xs text-slate-400">Past follow-up SLA</div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Urgent Tickets</span>
          <AlertTriangle className="h-4 w-4 text-rose-400" />
        </div>
        <div className="mt-1.5 text-xl font-semibold text-rose-300">
          {snapshot.urgent_tickets_count}
        </div>
        <div className="text-xs text-slate-400">Retainer churn signal</div>
      </div>

      <button
        type="button"
        onClick={onOpenApprovals}
        className={`rounded-xl border p-3.5 text-left transition ${
          snapshot.pending_approvals_count > 0
            ? "border-violet-500/60 bg-violet-950/40 hover:bg-violet-950/60"
            : "border-slate-800 bg-slate-900/80 hover:border-slate-700"
        }`}
      >
        <div className="flex items-center justify-between text-xs text-slate-300">
          <span>HITL Approvals</span>
          <ShieldAlert
            className={`h-4 w-4 ${
              snapshot.pending_approvals_count > 0 ? "text-violet-300" : "text-slate-500"
            }`}
          />
        </div>
        <div className="mt-1.5 text-xl font-semibold text-white">
          {snapshot.pending_approvals_count}
        </div>
        <div className="text-xs text-slate-400">
          {snapshot.pending_approvals_count > 0 ? "Click to review & approve" : "All clear"}
        </div>
      </button>
    </div>
  );
}
