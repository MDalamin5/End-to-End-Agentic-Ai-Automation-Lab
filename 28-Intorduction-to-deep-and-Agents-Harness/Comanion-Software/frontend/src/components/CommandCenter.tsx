import { useEffect, useMemo, useState } from "react";
import {
  Building2,
  Calendar,
  Check,
  CheckSquare,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  FileText,
  Mail,
  Phone,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  ThumbsUp,
  Timer,
  User,
  Video,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type {
  ActionRecommendation,
  Activity,
  CompanionBriefing,
  Company,
  Contact,
  CrmSnapshot,
  Deal,
} from "../api/types";

interface CommandCenterProps {
  snapshot: CrmSnapshot | null;
  briefing: CompanionBriefing | null;
  loading: boolean;
  refreshKey: number;
  onRefresh: () => void;
  onAccept: (id: number) => void;
  onSnooze: (id: number) => void;
  onDismiss: (id: number) => void;
  onAskCompanion: (prompt: string) => void;
  onCompleteActivity: (id: number) => void;
  onOpenApprovals: () => void;
}

type AttentionKind = "lead" | "activity";
type ActivityChannel = "call" | "task" | "meeting" | "email";

interface AttentionItem {
  key: string;
  kind: AttentionKind;
  channel: ActivityChannel;
  title: string;
  owner: string;
  companyName: string;
  timestamp: string;
  sortTime: number;
  priorityRank: number;
  outcomeLabel: string;
  outcomeText: string;
  summaryLabel: string;
  summaryText: string;
  offerText?: string;
  badgeText?: string;
  recommendation?: ActionRecommendation;
  activity?: Activity;
}

const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

function money(n: number): string {
  if (n >= 1_000_000) return `$${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1000) return `$${(n / 1000).toFixed(1)}K`;
  return `$${Math.round(n)}`;
}

function formatDateTime(iso: string | null): string {
  if (!iso) return "Scheduled";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-US", {
    month: "short",
    day: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function ChannelIcon({ channel }: { channel: ActivityChannel }) {
  if (channel === "call") return <Phone className="h-3 w-3" />;
  if (channel === "meeting") return <Video className="h-3 w-3" />;
  if (channel === "email") return <Mail className="h-3 w-3" />;
  return <CheckSquare className="h-3 w-3" />;
}

function AttentionCard({
  item,
  onAccept,
  onSnooze,
  onDismiss,
  onAskCompanion,
  onCompleteActivity,
}: {
  item: AttentionItem;
  onAccept: (id: number) => void;
  onSnooze: (id: number) => void;
  onDismiss: (id: number) => void;
  onAskCompanion: (prompt: string) => void;
  onCompleteActivity: (id: number) => void;
}) {
  const [outcomeOpen, setOutcomeOpen] = useState(true);
  const [summaryOpen, setSummaryOpen] = useState(true);

  return (
    <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/90 p-3.5 transition hover:border-slate-700">
      <div>
        {/* Channel header */}
        <div className="flex items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <ChannelIcon channel={item.channel} />
            {item.channel === "task" ? "ACTION / TASK" : item.channel}
          </span>
          {item.badgeText && (
            <span
              className={`rounded px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                item.badgeText === "DO NOW" || item.badgeText === "CRITICAL"
                  ? "bg-rose-500/20 text-rose-300"
                  : item.badgeText === "HIGH" || item.badgeText === "MISSED"
                    ? "bg-amber-500/20 text-amber-300"
                    : "bg-indigo-500/20 text-indigo-300"
              }`}
            >
              {item.badgeText}
            </span>
          )}
        </div>

        {/* Title */}
        <h4 className="mt-2 line-clamp-2 text-sm font-semibold text-white">{item.title}</h4>

        {/* Stacked metadata pills (Owner, Company, Timestamp) */}
        <div className="mt-2.5 flex flex-col items-start gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded border border-slate-800 bg-slate-950/80 px-2 py-0.5 text-[11px] text-slate-300">
            <User className="h-3 w-3 text-slate-400" />
            {item.owner}
          </span>
          <span className="inline-flex max-w-full items-center gap-1.5 truncate rounded border border-slate-800 bg-slate-950/80 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-200">
            <Building2 className="h-3 w-3 shrink-0 text-slate-400" />
            <span className="truncate">{item.companyName}</span>
          </span>
          <span className="inline-flex items-center gap-1.5 rounded border border-slate-800 bg-slate-950/80 px-2 py-0.5 text-[10px] text-slate-400">
            <Calendar className="h-3 w-3 text-slate-500" />
            {item.timestamp}
          </span>
        </div>

        {/* Collapsible OUTCOME / RATIONALE box */}
        <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/70">
          <button
            type="button"
            onClick={() => setOutcomeOpen((v) => !v)}
            className="flex w-full items-center justify-between px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200"
          >
            <span className="inline-flex items-center gap-1">
              <FileText className="h-3 w-3" /> {item.outcomeLabel}
            </span>
            <ChevronDown className={`h-3 w-3 transition ${outcomeOpen ? "" : "-rotate-90"}`} />
          </button>
          {outcomeOpen && (
            <div className="border-t border-slate-800/80 px-2.5 py-2 text-[11px] leading-relaxed text-slate-300">
              {item.outcomeText}
            </div>
          )}
        </div>

        {/* Collapsible SUMMARY / COACHING box */}
        <div className="mt-2 rounded-lg border border-slate-800 bg-slate-950/70">
          <button
            type="button"
            onClick={() => setSummaryOpen((v) => !v)}
            className="flex w-full items-center justify-between px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200"
          >
            <span className="inline-flex items-center gap-1">
              <FileText className="h-3 w-3" /> {item.summaryLabel}
            </span>
            <ChevronDown className={`h-3 w-3 transition ${summaryOpen ? "" : "-rotate-90"}`} />
          </button>
          {summaryOpen && (
            <div className="border-t border-slate-800/80 px-2.5 py-2 text-[11px] leading-relaxed text-slate-300">
              <p>{item.summaryText}</p>
              {item.offerText && item.offerText !== "None needed" && (
                <p className="mt-1.5 rounded bg-emerald-500/10 px-2 py-1 text-[10px] text-emerald-300">
                  <span className="font-semibold">Offer: </span>
                  {item.offerText}
                </p>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Card Footer Actions */}
      <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 pt-2.5">
        {item.recommendation ? (
          <>
            <button
              type="button"
              onClick={() => onAccept(item.recommendation!.id)}
              className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
            >
              <ThumbsUp className="h-3 w-3" /> Accept
            </button>
            <button
              type="button"
              onClick={() =>
                onAskCompanion(
                  `Prepare a concise call brief and follow-up email draft for: "${item.recommendation!.title}" (${item.recommendation!.entity_type} #${item.recommendation!.entity_id}).`
                )
              }
              className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-500/10 px-2 py-1 text-[11px] font-medium text-indigo-200 hover:bg-indigo-500/20"
            >
              <Sparkles className="h-3 w-3" /> Coach
            </button>
            <button
              type="button"
              onClick={() => onSnooze(item.recommendation!.id)}
              title="Snooze to tomorrow"
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
            >
              <Timer className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={() => onDismiss(item.recommendation!.id)}
              title="Dismiss"
              className="inline-flex items-center gap-1 rounded-md border border-slate-800 px-2 py-1 text-[11px] text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          </>
        ) : item.activity ? (
          <>
            {item.activity.status !== "completed" && (
              <button
                type="button"
                onClick={() => onCompleteActivity(item.activity!.id)}
                className="inline-flex items-center gap-1 rounded-md bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
              >
                <Check className="h-3 w-3" /> Mark Done
              </button>
            )}
            <button
              type="button"
              onClick={() =>
                onAskCompanion(
                  `Help me follow up on ${item.activity!.activity_type} "${item.activity!.summary}" (${item.activity!.entity_type} #${item.activity!.entity_id}).`
                )
              }
              className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-500/10 px-2 py-1 text-[11px] font-medium text-indigo-200 hover:bg-indigo-500/20"
            >
              <Sparkles className="h-3 w-3" /> Ask AI
            </button>
          </>
        ) : null}
      </div>
    </div>
  );
}

export function CommandCenter({
  snapshot,
  briefing,
  loading,
  refreshKey,
  onRefresh,
  onAccept,
  onSnooze,
  onDismiss,
  onAskCompanion,
  onCompleteActivity,
  onOpenApprovals,
}: CommandCenterProps) {
  const [monthIdx, setMonthIdx] = useState(11); // Dec
  const [year, setYear] = useState(2026);
  const [comparePeriods, setComparePeriods] = useState(true);
  const [myLeadsOnly, setMyLeadsOnly] = useState(false);

  const [scopeFilter, setScopeFilter] = useState<"mine" | "all" | "unassigned">("all");
  const [kindFilter, setKindFilter] = useState<"all" | "lead" | "activity">("all");
  const [ownerFilter, setOwnerFilter] = useState<string>("all");
  const [channelFilter, setChannelFilter] = useState<"all" | ActivityChannel>("all");
  const [sortBy, setSortBy] = useState<"newest" | "oldest" | "priority">("newest");

  const [deals, setDeals] = useState<Deal[]>([]);
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [companies, setCompanies] = useState<Company[]>([]);
  const [activities, setActivities] = useState<Activity[]>([]);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const [d, ct, co, act] = await Promise.all([
          api.getDeals(),
          api.getContacts(),
          api.getCompanies(),
          api.getActivities(),
        ]);
        if (active) {
          setDeals(d);
          setContacts(ct);
          setCompanies(co);
          setActivities(act);
        }
      } catch {
        // Core briefing/snapshot still renders cleanly
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [refreshKey]);

  const companyById = useMemo(() => {
    const map = new Map<number, Company>();
    for (const c of companies) map.set(c.id, c);
    return map;
  }, [companies]);

  const dealById = useMemo(() => {
    const map = new Map<number, Deal>();
    for (const d of deals) map.set(d.id, d);
    return map;
  }, [deals]);

  const contactById = useMemo(() => {
    const map = new Map<number, Contact>();
    for (const c of contacts) map.set(c.id, c);
    return map;
  }, [contacts]);

  // Derived KPI metrics from live DB records
  const qualifiedCount = useMemo(
    () => contacts.filter((c) => c.lead_status === "qualified").length,
    [contacts]
  );
  const wonDeals = useMemo(() => deals.filter((d) => d.stage === "closed_won"), [deals]);
  const lostDeals = useMemo(() => deals.filter((d) => d.stage === "closed_lost"), [deals]);
  const transferredLeads = useMemo(
    () => contacts.filter((c) => c.lead_status === "nurturing" || c.lead_status === "qualified").length,
    [contacts]
  );
  const wonAmount = useMemo(() => wonDeals.reduce((sum, d) => sum + d.amount, 0), [wonDeals]);
  const closedAmount = useMemo(
    () => [...wonDeals, ...lostDeals].reduce((sum, d) => sum + d.amount, 0),
    [wonDeals, lostDeals]
  );
  const winRatePct = closedAmount > 0 ? ((wonAmount / closedAmount) * 100).toFixed(1) : "0.0";

  const resolveEntityCompany = (entityType: string, entityId: number): string => {
    if (entityType === "company") return companyById.get(entityId)?.name ?? `Company #${entityId}`;
    if (entityType === "deal") return dealById.get(entityId)?.company_name ?? `Deal #${entityId}`;
    if (entityType === "contact")
      return contactById.get(entityId)?.company_name ?? `Contact #${entityId}`;
    return `${entityType} #${entityId}`;
  };

  // Build unified "Need your attention" items from AI Recommendations + Activities
  const allAttentionItems = useMemo<AttentionItem[]>(() => {
    const items: AttentionItem[] = [];
    const recs: ActionRecommendation[] = [
      ...(briefing?.do_now ? [briefing.do_now] : []),
      ...(briefing?.today_queue ?? []),
      ...(briefing?.tomorrow_plan ?? []),
    ];

    for (const rec of recs) {
      const channel: ActivityChannel =
        rec.action_type === "call"
          ? "call"
          : rec.action_type === "email"
            ? "email"
            : "task";
      const isDoNow = briefing?.do_now?.id === rec.id;
      items.push({
        key: `rec-${rec.id}`,
        kind: "lead",
        channel,
        title: rec.title,
        owner: "founder",
        companyName: resolveEntityCompany(rec.entity_type, rec.entity_id),
        timestamp: `Horizon: ${rec.horizon.toUpperCase()}`,
        sortTime: rec.created_at ? new Date(rec.created_at).getTime() : Date.now(),
        priorityRank: isDoNow ? 0 : rec.priority === "critical" ? 1 : rec.priority === "high" ? 2 : 3,
        outcomeLabel: "Rationale",
        outcomeText: rec.rationale,
        summaryLabel: "Coaching & Next Step",
        summaryText: rec.coaching_notes || "Follow agency playbook.",
        offerText: rec.recommended_offer,
        badgeText: isDoNow ? "DO NOW" : rec.priority.toUpperCase(),
        recommendation: rec,
      });
    }

    // Add missed/planned/recent activities
    const seenActivityIds = new Set<number>();
    const combinedActivities = [...(briefing?.missed_overdue ?? []), ...activities];
    for (const act of combinedActivities) {
      if (seenActivityIds.has(act.id)) continue;
      seenActivityIds.add(act.id);
      const channel: ActivityChannel =
        act.activity_type === "call"
          ? "call"
          : act.activity_type === "meeting"
            ? "meeting"
            : act.activity_type === "email"
              ? "email"
              : "task";
      items.push({
        key: `act-${act.id}`,
        kind: "activity",
        channel,
        title: act.activity_type === "call" ? "Follow-up" : act.summary,
        owner: act.created_by || "founder",
        companyName: resolveEntityCompany(act.entity_type, act.entity_id),
        timestamp: formatDateTime(act.due_at ?? act.created_at),
        sortTime: new Date(act.due_at ?? act.created_at ?? 0).getTime(),
        priorityRank: act.status === "missed" ? 1 : act.status === "planned" ? 2 : 4,
        outcomeLabel: "Outcome",
        outcomeText: act.outcome || (act.status === "missed" ? "Follow-up overdue — no outcome logged yet." : "Pending outcome."),
        summaryLabel: "Summary",
        summaryText: act.summary,
        badgeText: act.status === "missed" ? "MISSED" : act.status === "completed" ? "DONE" : "ACTIVE",
        activity: act,
      });
    }

    return items;
  }, [briefing, activities, companyById, dealById, contactById]);

  const owners = useMemo(
    () => Array.from(new Set(allAttentionItems.map((i) => i.owner))).sort(),
    [allAttentionItems]
  );

  const counts = useMemo(() => {
    return {
      all: allAttentionItems.length,
      lead: allAttentionItems.filter((i) => i.kind === "lead").length,
      activity: allAttentionItems.filter((i) => i.kind === "activity").length,
      mine: allAttentionItems.filter((i) => i.owner === "founder").length,
      unassigned: allAttentionItems.filter((i) => !i.owner || i.owner === "unassigned").length,
      call: allAttentionItems.filter((i) => i.channel === "call").length,
      task: allAttentionItems.filter((i) => i.channel === "task").length,
      meeting: allAttentionItems.filter((i) => i.channel === "meeting").length,
      email: allAttentionItems.filter((i) => i.channel === "email").length,
    };
  }, [allAttentionItems]);

  const filteredItems = useMemo(() => {
    const list = allAttentionItems.filter((item) => {
      if (myLeadsOnly && item.owner !== "founder") return false;
      if (scopeFilter === "mine" && item.owner !== "founder") return false;
      if (scopeFilter === "unassigned" && item.owner && item.owner !== "unassigned") return false;
      if (kindFilter !== "all" && item.kind !== kindFilter) return false;
      if (ownerFilter !== "all" && item.owner !== ownerFilter) return false;
      if (channelFilter !== "all" && item.channel !== channelFilter) return false;
      return true;
    });

    return [...list].sort((a, b) => {
      if (sortBy === "priority") return a.priorityRank - b.priorityRank;
      if (sortBy === "oldest") return a.sortTime - b.sortTime;
      return b.sortTime - a.sortTime;
    });
  }, [allAttentionItems, myLeadsOnly, scopeFilter, kindFilter, ownerFilter, channelFilter, sortBy]);

  const shiftMonth = (delta: number) => {
    const next = monthIdx + delta;
    if (next < 0) {
      setMonthIdx(11);
      setYear((y) => y - 1);
    } else if (next > 11) {
      setMonthIdx(0);
      setYear((y) => y + 1);
    } else {
      setMonthIdx(next);
    }
  };

  return (
    <div className="space-y-4">
      {/* Top Dashboard Header Bar (JOGAJOG Style) */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-lg font-bold tracking-tight text-white">Dashboard</h2>

        <div className="flex flex-wrap items-center gap-2">
          {/* Month Selector */}
          <div className="inline-flex items-center rounded-lg border border-slate-700 bg-slate-900 text-xs font-medium text-white">
            <button
              type="button"
              onClick={() => shiftMonth(-1)}
              className="px-2 py-1.5 text-slate-400 hover:text-white"
              aria-label="Previous month"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-[74px] text-center">
              {MONTHS[monthIdx]} {year}
            </span>
            <button
              type="button"
              onClick={() => shiftMonth(1)}
              className="px-2 py-1.5 text-slate-400 hover:text-white"
              aria-label="Next month"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <button
            type="button"
            onClick={() => setComparePeriods((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              comparePeriods
                ? "border-indigo-500/50 bg-indigo-600/20 text-indigo-200"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            <Calendar className="h-3.5 w-3.5" /> Compare Periods
          </button>

          <button
            type="button"
            onClick={() => setMyLeadsOnly((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              myLeadsOnly
                ? "border-indigo-500 bg-indigo-600 text-white"
                : "border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800"
            }`}
          >
            <User className="h-3.5 w-3.5" /> My Leads
          </button>
        </div>
      </div>

      {/* 7-Column Architectural KPI Strip */}
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-slate-800 bg-slate-800 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-7">
        {/* 1. NEW LEADS */}
        <div className="bg-slate-900/95 p-3.5">
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-indigo-300">
              NEW LEADS
            </span>
            {comparePeriods && (
              <span className="text-[10px] font-semibold text-emerald-400">+12.5% ↗</span>
            )}
          </div>
          <div className="mt-2 text-[11px] text-slate-400">New Leads This Month</div>
          <div className="mt-1 text-xl font-bold text-white">
            {snapshot?.contacts_count ?? contacts.length}
          </div>
          <div className="mt-1 text-[10px] text-slate-500">Total contacts in CRM</div>
        </div>

        {/* 2. PROSPECT */}
        <div className="bg-slate-900/95 p-3.5">
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-sky-300">
              PROSPECT
            </span>
            {comparePeriods && (
              <span className="text-[10px] font-semibold text-emerald-400">+24.0% ↗</span>
            )}
          </div>
          <div className="mt-2 text-[11px] text-slate-400">Qualified Prospects</div>
          <div className="mt-1 text-xl font-bold text-white">{qualifiedCount}</div>
          <div className="mt-1 text-[10px] text-slate-500">ICP qualified leads</div>
        </div>

        {/* 3. PIPELINE */}
        <div className="bg-slate-900/95 p-3.5">
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-emerald-300">
              PIPELINE
            </span>
            {comparePeriods && (
              <span className="text-[10px] font-semibold text-emerald-400">+8.4% ↗</span>
            )}
          </div>
          <div className="mt-2 text-[11px] text-slate-400">Total Pipeline Value</div>
          <div className="mt-1 text-xl font-bold text-white">
            {money(snapshot?.open_pipeline_value ?? 0)}
          </div>
          <div className="mt-1 text-[10px] text-slate-500">
            {snapshot?.open_deals_count ?? 0} open deals (live)
          </div>
        </div>

        {/* 4. WIN RATE */}
        <div className="bg-slate-900/95 p-3.5">
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-amber-300">
              WIN RATE
            </span>
          </div>
          <div className="mt-2 text-[11px] text-slate-400">Amount Conversion</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-xl font-bold text-white">{winRatePct}%</span>
            <span className="truncate text-[10px] text-slate-400">
              {money(wonAmount)} Won
            </span>
          </div>
          <div className="mt-2 flex flex-wrap gap-1 text-[9px] font-semibold">
            <span title="Win" className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-emerald-300">
              W: {wonDeals.length}
            </span>
            <span title="Loss" className="rounded bg-rose-500/20 px-1.5 py-0.5 text-rose-300">
              L: {lostDeals.length}
            </span>
            <span title="Transfer Lead" className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">
              T: {transferredLeads}
            </span>
          </div>
        </div>

        {/* 5. OVERDUE */}
        <div className="bg-slate-900/95 p-3.5">
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-rose-300">
              OVERDUE
            </span>
            {comparePeriods && (
              <span className="text-[10px] font-semibold text-rose-400">SLA Alert</span>
            )}
          </div>
          <div className="mt-2 text-[11px] text-slate-400">Overdue &amp; Stale</div>
          <div className="mt-1 text-xl font-bold text-white">
            {(briefing?.missed_overdue_count ?? 0) + (snapshot?.stale_deals_count ?? 0)}
          </div>
          <div className="mt-2 flex flex-wrap gap-1 text-[9px] font-semibold">
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-white">
              STALE {snapshot?.stale_deals_count ?? 0}
            </span>
            <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-sky-300">
              URG {snapshot?.urgent_tickets_count ?? 0}
            </span>
            <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-rose-300">
              MISS {briefing?.missed_overdue_count ?? 0}
            </span>
          </div>
        </div>

        {/* 6. FORECAST */}
        <div className="bg-slate-900/95 p-3.5">
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-violet-300">
              FORECAST
            </span>
          </div>
          <div className="mt-2 text-[11px] text-slate-400">Weighted Forecast</div>
          <div className="mt-1 text-xl font-bold text-white">
            {money(snapshot?.weighted_pipeline_value ?? 0)}
          </div>
          <div className="mt-1 text-[10px] text-sky-300/90">
            MRR {money(snapshot?.retainer_mrr ?? 0)}/mo
          </div>
        </div>

        {/* 7. SDR ACTIVITY / HITL */}
        <button
          type="button"
          onClick={onOpenApprovals}
          className="bg-slate-900/95 p-3.5 text-left transition hover:bg-slate-800/80"
        >
          <div className="flex items-center justify-between gap-1">
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-slate-300">
              SDR / HITL
            </span>
            {(snapshot?.pending_approvals_count ?? 0) > 0 && (
              <span className="text-[10px] font-semibold text-violet-300">Review ↗</span>
            )}
          </div>
          <div className="mt-2 text-[11px] text-slate-400">Done Today / HITL</div>
          <div className="mt-1 text-xl font-bold text-white">
            {briefing?.completed_today_count ?? 0}
            <span className="ml-1.5 text-xs font-medium text-violet-300">
              ({snapshot?.pending_approvals_count ?? 0} HITL)
            </span>
          </div>
          <div className="mt-1 text-[10px] text-slate-500">
            {snapshot?.pending_drafts_count ?? 0} drafts pending
          </div>
        </button>
      </div>

      {/* NEED YOUR ATTENTION SECTION */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        {/* Section Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldCheck className="h-4 w-4 text-indigo-400" />
            <span>Need your attention</span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Mine | All | Unassigned Segmented Control */}
            <div className="inline-flex overflow-hidden rounded-lg border border-slate-800 bg-slate-900 text-[11px]">
              {(
                [
                  ["mine", `Mine ${counts.mine}`],
                  ["all", `All ${counts.all}`],
                  ["unassigned", `Unassigned ${counts.unassigned}`],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setScopeFilter(id)}
                  className={`px-2.5 py-1 font-medium transition ${
                    scopeFilter === id
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
              Refresh AI Plan
            </button>
          </div>
        </div>

        {/* Filter Toolbar Row */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {/* All | Lead | Activity */}
            <div className="inline-flex overflow-hidden rounded-lg border border-slate-800 bg-slate-900 text-[11px]">
              {(
                [
                  ["all", "All", counts.all],
                  ["lead", "Lead", counts.lead],
                  ["activity", "Activity", counts.activity],
                ] as const
              ).map(([id, label, count]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setKindFilter(id)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 font-medium transition ${
                    kindFilter === id
                      ? "bg-indigo-600 text-white"
                      : "text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <span>{label}</span>
                  <span
                    className={`rounded px-1 text-[10px] ${
                      kindFilter === id ? "bg-indigo-500 text-white" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {count}
                  </span>
                </button>
              ))}
            </div>

            {/* Owner Dropdown */}
            <select
              aria-label="Filter by owner"
              value={ownerFilter}
              onChange={(e) => setOwnerFilter(e.target.value)}
              className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value="all">All Owners</option>
              {owners.map((o) => (
                <option key={o} value={o}>
                  {o}
                </option>
              ))}
            </select>

            {/* Activity Channel Pills */}
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  ["call", `Call (${counts.call})`],
                  ["task", `Task (${counts.task})`],
                  ["meeting", `Meeting (${counts.meeting})`],
                  ["email", `Email (${counts.email})`],
                ] as const
              ).map(([ch, label]) => (
                <button
                  key={ch}
                  type="button"
                  onClick={() => setChannelFilter((prev) => (prev === ch ? "all" : ch))}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                    channelFilter === ch
                      ? "border-indigo-500 bg-indigo-600/25 text-indigo-200"
                      : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <ChannelIcon channel={ch} />
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* Sort + Refresh */}
          <div className="flex items-center gap-1.5 text-[11px]">
            <span className="text-slate-500">Sort:</span>
            <select
              aria-label="Sort attention items"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as "newest" | "oldest" | "priority")}
              className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value="newest">Newest first</option>
              <option value="priority">Highest priority</option>
              <option value="oldest">Oldest first</option>
            </select>
          </div>
        </div>

        {/* Multi-Column Attention Cards Grid */}
        {filteredItems.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-8 text-center">
            <p className="text-xs text-slate-400">No items match the current filters.</p>
            <button
              type="button"
              onClick={onRefresh}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
            >
              <Sparkles className="h-3.5 w-3.5" /> Refresh Companion Recommendations
            </button>
          </div>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 2xl:grid-cols-3">
            {filteredItems.map((item) => (
              <AttentionCard
                key={item.key}
                item={item}
                onAccept={onAccept}
                onSnooze={onSnooze}
                onDismiss={onDismiss}
                onAskCompanion={onAskCompanion}
                onCompleteActivity={onCompleteActivity}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
