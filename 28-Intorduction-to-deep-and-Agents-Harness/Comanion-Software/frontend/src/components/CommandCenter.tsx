import { useEffect, useMemo, useState } from "react";
import {
  Building2,
  Calendar,
  Check,
  CheckSquare,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Mail,
  Phone,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  ThumbsUp,
  Timer,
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
  companyName: string;
  timestamp: string;
  sortTime: number;
  priorityRank: number;
  previewText: string;
  detailText: string;
  offerText?: string;
  badgeText?: string;
  recommendation?: ActionRecommendation;
  activity?: Activity;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const INITIAL_CARD_LIMIT = 6;

function money(n: number): string {
  if (n >= 1_000_000) return `$${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1000) return `$${(n / 1000).toFixed(1)}K`;
  return `$${Math.round(n)}`;
}

function formatShortDate(iso: string | null): string {
  if (!iso) return "Scheduled";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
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
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/90 p-3.5 transition hover:border-slate-700">
      <div>
        <div className="flex items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <ChannelIcon channel={item.channel} />
            {item.channel === "task" ? "Action" : item.channel}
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

        <h4 className="mt-1.5 line-clamp-2 text-sm font-semibold text-white">{item.title}</h4>

        <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-400">
          <span className="inline-flex items-center gap-1 truncate font-medium text-slate-300">
            <Building2 className="h-3 w-3 shrink-0 text-slate-500" />
            <span className="truncate">{item.companyName}</span>
          </span>
          <span className="inline-flex items-center gap-1 text-slate-500">
            <Calendar className="h-3 w-3" />
            {item.timestamp}
          </span>
        </div>

        <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-slate-300">
          {item.previewText}
        </p>

        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="mt-2 inline-flex items-center gap-1 text-[11px] font-medium text-slate-400 hover:text-indigo-300"
        >
          <ChevronDown className={`h-3 w-3 transition ${expanded ? "rotate-180" : ""}`} />
          {expanded ? "Hide details" : "Outcome & coaching"}
        </button>

        {expanded && (
          <div className="mt-2 space-y-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-[11px] leading-relaxed text-slate-300">
            <p>{item.detailText}</p>
            {item.offerText && item.offerText !== "None needed" && (
              <p className="rounded bg-emerald-500/10 px-2 py-1 text-[10px] text-emerald-300">
                <span className="font-semibold">Offer: </span>
                {item.offerText}
              </p>
            )}
          </div>
        )}
      </div>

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
              className="rounded-md border border-slate-700 p-1 text-slate-300 hover:bg-slate-800"
            >
              <Timer className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={() => onDismiss(item.recommendation!.id)}
              title="Dismiss"
              className="rounded-md border border-slate-800 p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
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
  const [monthIdx, setMonthIdx] = useState(11);
  const [year, setYear] = useState(2026);
  const [kindFilter, setKindFilter] = useState<"all" | "lead" | "activity">("all");
  const [channelFilter, setChannelFilter] = useState<"all" | ActivityChannel>("all");
  const [sortBy, setSortBy] = useState<"priority" | "newest">("priority");
  const [showAll, setShowAll] = useState(false);

  const [deals, setDeals] = useState<Deal[]>([]);
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [companies, setCompanies] = useState<Company[]>([]);
  const [activities, setActivities] = useState<Activity[]>([]);

  useEffect(() => {
    let active = true;
    Promise.all([api.getDeals(), api.getContacts(), api.getCompanies(), api.getActivities()])
      .then(([d, ct, co, act]) => {
        if (active) {
          setDeals(d);
          setContacts(ct);
          setCompanies(co);
          setActivities(act);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [refreshKey]);

  const companyById = useMemo(() => new Map(companies.map((c) => [c.id, c])), [companies]);
  const dealById = useMemo(() => new Map(deals.map((d) => [d.id, d])), [deals]);
  const contactById = useMemo(() => new Map(contacts.map((c) => [c.id, c])), [contacts]);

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

  const allAttentionItems = useMemo<AttentionItem[]>(() => {
    const items: AttentionItem[] = [];
    const recs: ActionRecommendation[] = [
      ...(briefing?.do_now ? [briefing.do_now] : []),
      ...(briefing?.today_queue ?? []),
      ...(briefing?.tomorrow_plan ?? []),
    ];

    for (const rec of recs) {
      const channel: ActivityChannel =
        rec.action_type === "call" ? "call" : rec.action_type === "email" ? "email" : "task";
      const isDoNow = briefing?.do_now?.id === rec.id;
      items.push({
        key: `rec-${rec.id}`,
        kind: "lead",
        channel,
        title: rec.title,
        companyName: resolveEntityCompany(rec.entity_type, rec.entity_id),
        timestamp: rec.horizon.toUpperCase(),
        sortTime: rec.created_at ? new Date(rec.created_at).getTime() : Date.now(),
        priorityRank: isDoNow ? 0 : rec.priority === "critical" ? 1 : rec.priority === "high" ? 2 : 3,
        previewText: rec.rationale,
        detailText: rec.coaching_notes || "Follow agency playbook.",
        offerText: rec.recommended_offer,
        badgeText: isDoNow ? "DO NOW" : rec.priority.toUpperCase(),
        recommendation: rec,
      });
    }

    // Only surface open/missed activities that actually need attention (not already completed noise)
    const seenIds = new Set<number>();
    const actionable = [
      ...(briefing?.missed_overdue ?? []),
      ...activities.filter((a) => a.status !== "completed"),
    ];
    for (const act of actionable) {
      if (seenIds.has(act.id)) continue;
      seenIds.add(act.id);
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
        title: act.summary,
        companyName: resolveEntityCompany(act.entity_type, act.entity_id),
        timestamp: formatShortDate(act.due_at ?? act.created_at),
        sortTime: new Date(act.due_at ?? act.created_at ?? 0).getTime(),
        priorityRank: act.status === "missed" ? 1 : 2,
        previewText:
          act.outcome ||
          (act.status === "missed" ? "Overdue — needs immediate follow-up." : "Planned next step."),
        detailText: act.summary,
        badgeText: act.status === "missed" ? "MISSED" : "ACTIVE",
        activity: act,
      });
    }
    return items;
  }, [briefing, activities, companyById, dealById, contactById]);

  const counts = useMemo(
    () => ({
      all: allAttentionItems.length,
      lead: allAttentionItems.filter((i) => i.kind === "lead").length,
      activity: allAttentionItems.filter((i) => i.kind === "activity").length,
      call: allAttentionItems.filter((i) => i.channel === "call").length,
      task: allAttentionItems.filter((i) => i.channel === "task").length,
      meeting: allAttentionItems.filter((i) => i.channel === "meeting").length,
      email: allAttentionItems.filter((i) => i.channel === "email").length,
    }),
    [allAttentionItems]
  );

  const filteredItems = useMemo(() => {
    const list = allAttentionItems.filter((item) => {
      if (kindFilter !== "all" && item.kind !== kindFilter) return false;
      if (channelFilter !== "all" && item.channel !== channelFilter) return false;
      return true;
    });
    return [...list].sort((a, b) =>
      sortBy === "priority" ? a.priorityRank - b.priorityRank : b.sortTime - a.sortTime
    );
  }, [allAttentionItems, kindFilter, channelFilter, sortBy]);

  const visibleItems = showAll ? filteredItems : filteredItems.slice(0, INITIAL_CARD_LIMIT);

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
      {/* Clean Dashboard Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-lg font-bold tracking-tight text-white">Dashboard</h2>

        <div className="flex items-center gap-2">
          <div className="inline-flex items-center rounded-lg border border-slate-800 bg-slate-900 text-xs font-medium text-white">
            <button
              type="button"
              onClick={() => shiftMonth(-1)}
              className="px-2 py-1.5 text-slate-400 hover:text-white"
              aria-label="Previous month"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-[70px] text-center">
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
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh AI
          </button>
        </div>
      </div>

      {/* Focused 4-Card KPI Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-4">
          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-emerald-300">
            Pipeline
          </span>
          <div className="mt-2 text-2xl font-bold text-white">
            {money(snapshot?.open_pipeline_value ?? 0)}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {snapshot?.open_deals_count ?? 0} open deals · {snapshot?.contacts_count ?? contacts.length} leads
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-4">
          <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-amber-300">
            Win Rate
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-white">{winRatePct}%</span>
            <span className="text-xs text-slate-400">{money(wonAmount)} won</span>
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1.5 text-[10px] font-semibold">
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

        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-4">
          <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-rose-300">
            Overdue &amp; Risk
          </span>
          <div className="mt-2 text-2xl font-bold text-white">
            {(briefing?.missed_overdue_count ?? 0) + (snapshot?.stale_deals_count ?? 0)}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1.5 text-[10px] font-semibold">
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-200">
              Stale {snapshot?.stale_deals_count ?? 0}
            </span>
            <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-sky-300">
              Urgent {snapshot?.urgent_tickets_count ?? 0}
            </span>
            <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-rose-300">
              Missed {briefing?.missed_overdue_count ?? 0}
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={onOpenApprovals}
          className="rounded-xl border border-slate-800 bg-slate-900/95 p-4 text-left transition hover:border-slate-700"
        >
          <div className="flex items-center justify-between">
            <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-violet-300">
              Forecast
            </span>
            {(snapshot?.pending_approvals_count ?? 0) > 0 && (
              <span className="text-[10px] font-semibold text-violet-300">
                {snapshot?.pending_approvals_count} HITL ↗
              </span>
            )}
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {money(snapshot?.weighted_pipeline_value ?? 0)}
          </div>
          <div className="mt-1 text-xs text-sky-300/90">
            MRR {money(snapshot?.retainer_mrr ?? 0)}/mo · {briefing?.completed_today_count ?? 0} done today
          </div>
        </button>
      </div>

      {/* Need Your Attention (Clean, Capped, Scannable) */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldCheck className="h-4 w-4 text-indigo-400" />
            <span>Need your attention</span>
            <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-300">
              {filteredItems.length}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex overflow-hidden rounded-lg border border-slate-800 bg-slate-900 text-[11px]">
              {(
                [
                  ["all", `All ${counts.all}`],
                  ["lead", `Lead ${counts.lead}`],
                  ["activity", `Activity ${counts.activity}`],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setKindFilter(id)}
                  className={`px-2.5 py-1 font-medium transition ${
                    kindFilter === id
                      ? "bg-indigo-600 text-white"
                      : "text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="hidden flex-wrap items-center gap-1 sm:flex">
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
                      ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
                      : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <ChannelIcon channel={ch} />
                  {label}
                </button>
              ))}
            </div>

            <select
              aria-label="Sort attention items"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as "priority" | "newest")}
              className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value="priority">Priority first</option>
              <option value="newest">Newest first</option>
            </select>
          </div>
        </div>

        {visibleItems.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-8 text-center">
            <p className="text-xs text-slate-400">All clear — nothing urgent matches this filter.</p>
            <button
              type="button"
              onClick={onRefresh}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
            >
              <Sparkles className="h-3.5 w-3.5" /> Refresh AI Plan
            </button>
          </div>
        ) : (
          <>
            <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {visibleItems.map((item) => (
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

            {filteredItems.length > INITIAL_CARD_LIMIT && (
              <div className="mt-4 flex justify-center">
                <button
                  type="button"
                  onClick={() => setShowAll((v) => !v)}
                  className="rounded-lg border border-slate-800 bg-slate-900 px-4 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-700 hover:text-white"
                >
                  {showAll
                    ? "Show fewer"
                    : `Show all ${filteredItems.length} items (+${filteredItems.length - INITIAL_CARD_LIMIT} more)`}
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
