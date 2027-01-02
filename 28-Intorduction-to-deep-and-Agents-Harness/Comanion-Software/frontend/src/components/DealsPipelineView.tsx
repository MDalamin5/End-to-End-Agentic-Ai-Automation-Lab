import { useCallback, useEffect, useState } from "react";
import {
  Calendar,
  Check,
  ChevronRight,
  ClipboardCheck,
  FileText,
  Plus,
  RefreshCw,
  Sparkles,
  Upload,
  User,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type { Company, Contact, Deal, Deal360, WorkspaceFileEntry } from "../api/types";
import { ActivityTimeline } from "./ActivityTimeline";
import { CrmFormModal, type CrmModalKind } from "./CrmFormModal";

interface DealsPipelineViewProps {
  refreshKey: number;
  onDataChanged: () => Promise<void> | void;
  onAskCompanion?: (prompt: string) => void;
}

interface MeddicNotes {
  metrics: string;
  economicBuyer: string;
  decisionCriteria: string;
  decisionProcess: string;
  identifyPain: string;
  champion: string;
}

const EMPTY_MEDDIC: MeddicNotes = {
  metrics: "",
  economicBuyer: "",
  decisionCriteria: "",
  decisionProcess: "",
  identifyPain: "",
  champion: "",
};

const PIPELINE_STAGES: { id: Deal["stage"]; label: string; slaDays: number }[] = [
  { id: "inbound", label: "Inbound", slaDays: 2 },
  { id: "discovery", label: "Discovery", slaDays: 5 },
  { id: "proposal_sent", label: "Proposal", slaDays: 10 },
  { id: "negotiation", label: "Negotiation", slaDays: 7 },
  { id: "closed_won", label: "Closed", slaDays: 14 },
];

const STAGE_ORDER: Record<Deal["stage"], number> = {
  inbound: 0,
  discovery: 1,
  proposal_sent: 2,
  negotiation: 3,
  closed_won: 4,
  closed_lost: 4,
};

function money(n: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(n);
}

function formatDateLabel(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
}

function scoreTier(score: number): { label: "HOT" | "WARM" | "COLD"; cls: string } {
  if (score >= 75) return { label: "HOT", cls: "bg-emerald-500/20 text-emerald-300" };
  if (score >= 45) return { label: "WARM", cls: "bg-amber-500/20 text-amber-300" };
  return { label: "COLD", cls: "bg-slate-800 text-slate-300" };
}

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result ?? "");
      const idx = result.indexOf(",");
      resolve(idx >= 0 ? result.slice(idx + 1) : result);
    };
    reader.onerror = () => reject(new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });
}

export function DealsPipelineView({
  refreshKey,
  onDataChanged,
  onAskCompanion,
}: DealsPipelineViewProps) {
  const [deals, setDeals] = useState<Deal[]>([]);
  const [companies, setCompanies] = useState<Company[]>([]);
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [selectedDealId, setSelectedDealId] = useState<number | null>(null);
  const [detail, setDetail] = useState<Deal360 | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const [loadingList, setLoadingList] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Editable Deal Details form state
  const [title, setTitle] = useState("");
  const [dealType, setDealType] = useState<Deal["deal_type"]>("project");
  const [amount, setAmount] = useState("0");
  const [probability, setProbability] = useState("20");
  const [owner, setOwner] = useState("founder");
  const [expectedCloseDate, setExpectedCloseDate] = useState("");
  const [renewalDate, setRenewalDate] = useState("");
  const [savingDeal, setSavingDeal] = useState(false);
  const [savedBanner, setSavedBanner] = useState(false);

  // Documents & MEDDIC state
  const [dealDocs, setDealDocs] = useState<WorkspaceFileEntry[]>([]);
  const [uploadingDoc, setUploadingDoc] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [meddicOpen, setMeddicOpen] = useState(false);
  const [meddic, setMeddic] = useState<MeddicNotes>(EMPTY_MEDDIC);
  const [companySectionOpen, setCompanySectionOpen] = useState(false);
  const [docsSectionOpen, setDocsSectionOpen] = useState(false);

  // Quick modal state
  const [modalKind, setModalKind] = useState<CrmModalKind | null>(null);

  const loadList = useCallback(async () => {
    setLoadingList(true);
    setError(null);
    try {
      const [dList, coList, ctList] = await Promise.all([
        api.getDeals(),
        api.getCompanies(),
        api.getContacts(),
      ]);
      setDeals(dList);
      setCompanies(coList);
      setContacts(ctList);
      setSelectedDealId((prev) => {
        if (prev && dList.some((d) => d.id === prev)) return prev;
        return dList[0]?.id ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingList(false);
    }
  }, []);

  const loadDealDocs = useCallback(async (dealId: number) => {
    try {
      const res = await api.getWorkspaceFiles();
      const prefix = `documents/deal_${dealId}/`;
      setDealDocs(res.files.filter((f) => f.path.startsWith(prefix)));
    } catch {
      setDealDocs([]);
    }
  }, []);

  const loadDetail = useCallback(
    async (dealId: number) => {
      setLoadingDetail(true);
      try {
        const d360 = await api.getDeal360(dealId);
        setDetail(d360);
        setTitle(d360.deal.title);
        setDealType(d360.deal.deal_type);
        setAmount(String(d360.deal.amount));
        setProbability(String(d360.deal.probability));
        setOwner(d360.deal.owner);
        setExpectedCloseDate(d360.deal.expected_close_date ?? "");
        setRenewalDate(d360.deal.renewal_date ?? "");
        await loadDealDocs(dealId);
        try {
          const saved = localStorage.getItem(`companion_meddic_deal_${dealId}`);
          setMeddic(saved ? (JSON.parse(saved) as MeddicNotes) : EMPTY_MEDDIC);
        } catch {
          setMeddic(EMPTY_MEDDIC);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingDetail(false);
      }
    },
    [loadDealDocs]
  );

  useEffect(() => {
    void loadList();
  }, [loadList, refreshKey]);

  useEffect(() => {
    if (selectedDealId !== null) {
      void loadDetail(selectedDealId);
    }
  }, [selectedDealId, loadDetail, refreshKey]);

  const handleStageClick = async (nextStage: Deal["stage"]) => {
    if (!detail || detail.deal.stage === nextStage) return;
    await api.updateDeal(detail.deal.id, { stage: nextStage });
    await loadDetail(detail.deal.id);
    await onDataChanged();
  };

  const handleSaveChanges = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!detail) return;
    setSavingDeal(true);
    setSavedBanner(false);
    try {
      await api.updateDeal(detail.deal.id, {
        title: title.trim() || detail.deal.title,
        deal_type: dealType,
        amount: Number(amount) || 0,
        probability: Math.max(0, Math.min(100, Number(probability) || 0)),
        owner: owner.trim() || detail.deal.owner,
        expected_close_date: expectedCloseDate || null,
        renewal_date: renewalDate || null,
      });
      await loadDetail(detail.deal.id);
      await onDataChanged();
      setSavedBanner(true);
      setTimeout(() => setSavedBanner(false), 2000);
    } finally {
      setSavingDeal(false);
    }
  };

  const handleFileUpload = async (
    category: "proposal" | "boq",
    e: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = e.target.files?.[0];
    if (!file || !detail) return;
    setUploadingDoc(true);
    setUploadStatus(null);
    try {
      const contentBase64 = await fileToBase64(file);
      const uploaded = await api.uploadWorkspaceFile({
        folder: `documents/deal_${detail.deal.id}`,
        filename: `${category}_${file.name}`,
        content_base64: contentBase64,
      });
      setUploadStatus(`Uploaded ${uploaded.virtual_path}`);
      await loadDealDocs(detail.deal.id);
    } catch (err) {
      setUploadStatus(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploadingDoc(false);
      e.target.value = "";
    }
  };

  const handleSaveMeddic = () => {
    if (!detail) return;
    try {
      localStorage.setItem(`companion_meddic_deal_${detail.deal.id}`, JSON.stringify(meddic));
    } catch {
      // Ignore storage errors
    }
    setMeddicOpen(false);
  };

  if (loadingList) {
    return (
      <div className="flex items-center justify-center py-16 text-sm text-slate-400">
        <RefreshCw className="mr-2 h-4 w-4 animate-spin" /> Loading pipeline...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-4 text-xs text-rose-200">
        Failed to load pipeline: {error}
      </div>
    );
  }

  if (!detail) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-8 text-center">
        <p className="text-sm text-slate-300">No deals in the pipeline yet.</p>
        <button
          type="button"
          onClick={() => setModalKind("deal")}
          className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
        >
          <Plus className="h-3.5 w-3.5" /> Create First Deal
        </button>
      </div>
    );
  }

  const { deal, company, contact, activities, email_drafts: emailDrafts } = detail;
  const activeStageIdx = STAGE_ORDER[deal.stage] ?? 0;
  const currentStageMeta = PIPELINE_STAGES[activeStageIdx] ?? PIPELINE_STAGES[0];
  const leadScore = contact?.lead_score ?? company?.health_score ?? 50;
  const tier = scoreTier(leadScore);
  const meddicFilledCount = Object.values(meddic).filter((v) => v.trim().length > 0).length;

  return (
    <div className="relative space-y-4">
      {/* Top Action Bar + Collapsible Deal Drawer Trigger */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setDrawerOpen((v) => !v)}
            title="Switch Deal"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              drawerOpen
                ? "border-indigo-500/60 bg-indigo-600/20 text-indigo-200"
                : "border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800"
            }`}
          >
            <ChevronRight className={`h-4 w-4 transition ${drawerOpen ? "rotate-90" : ""}`} />
            <span>Deals ({deals.length})</span>
          </button>

          <select
            aria-label="Select deal"
            value={deal.id}
            onChange={(e) => setSelectedDealId(Number(e.target.value))}
            className="max-w-xs truncate rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs font-medium text-white focus:border-indigo-500 focus:outline-none"
          >
            {deals.map((d) => (
              <option key={d.id} value={d.id}>
                {d.company_name} — {d.title} ({money(d.amount)})
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          {loadingDetail && <RefreshCw className="h-3.5 w-3.5 animate-spin text-slate-400" />}
          <button
            type="button"
            onClick={() => setModalKind("deal")}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            <Plus className="h-3.5 w-3.5" /> New Deal
          </button>
        </div>
      </div>

      {/* Collapsible Deal Switcher Drawer */}
      {drawerOpen && (
        <div className="grid grid-cols-1 gap-2 rounded-xl border border-slate-800 bg-slate-900/90 p-3 sm:grid-cols-2 lg:grid-cols-3">
          {deals.map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => {
                setSelectedDealId(d.id);
                setDrawerOpen(false);
              }}
              className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
                d.id === deal.id
                  ? "border-indigo-500 bg-indigo-600/15 text-white"
                  : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-700"
              }`}
            >
              <div className="min-w-0 pr-2">
                <div className="truncate font-semibold">{d.company_name}</div>
                <div className="truncate text-[11px] text-slate-400">{d.title}</div>
              </div>
              <div className="shrink-0 text-right">
                <div className="font-semibold text-emerald-300">{money(d.amount)}</div>
                <div className="text-[10px] uppercase text-slate-500">
                  {d.stage.replace("_", " ")}
                </div>
              </div>
            </button>
          ))}
        </div>
      )}

      {/* Top Horizontal Lead Pipeline Summary Strip */}
      <div className="grid grid-cols-2 divide-y divide-slate-800 rounded-xl border border-slate-800 bg-slate-900/90 md:grid-cols-6 md:divide-x md:divide-y-0">
        <div className="p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Lead Pipeline
          </div>
          <div className="mt-1 truncate text-sm font-bold uppercase tracking-tight text-white">
            {company?.name ?? deal.company_name ?? "Company"}
          </div>
          <div className="mt-0.5 truncate text-[11px] text-slate-400">{deal.title}</div>
        </div>

        <div className="p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Contact Person
          </div>
          <div className="mt-1 truncate text-xs font-semibold text-white">
            {contact?.full_name ?? deal.contact_name ?? "Unassigned"}
          </div>
          <div className="truncate text-[11px] text-slate-400">
            {contact?.job_title || "Decision Maker"}
          </div>
          <div className="truncate text-[10px] text-slate-500">
            {contact?.phone || contact?.email}
          </div>
        </div>

        <div className="p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Offer / Type
          </div>
          <div className="mt-1 text-xs font-semibold capitalize text-white">
            {deal.deal_type.replace("_", " ")}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">Win Prob: {deal.probability}%</div>
        </div>

        <div className="p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Amount
          </div>
          <div className="mt-1 text-base font-bold text-emerald-300">{money(deal.amount)}</div>
          <div className="text-[10px] text-slate-500">
            Weighted: {money((deal.amount * deal.probability) / 100)}
          </div>
        </div>

        <div className="p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Assigned To
          </div>
          <div className="mt-1 truncate text-xs font-semibold capitalize text-white">
            {deal.owner}
          </div>
          <div className="truncate text-[11px] text-slate-400">Agency Owner</div>
          <div className="truncate text-[10px] text-slate-500">
            Close: {formatDateLabel(deal.expected_close_date)}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 p-3.5">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Lead Score
            </div>
            <div className="mt-1.5 flex items-center gap-2">
              <div className="grid h-7 w-7 grid-cols-2 gap-0.5 rounded border border-slate-700 bg-slate-950 p-0.5">
                <span
                  className={`rounded-[1px] ${leadScore >= 25 ? "bg-indigo-500/70" : "bg-slate-800"}`}
                />
                <span
                  className={`rounded-[1px] ${leadScore >= 50 ? "bg-indigo-500/70" : "bg-slate-800"}`}
                />
                <span
                  className={`rounded-[1px] ${leadScore >= 75 ? "bg-emerald-400" : "bg-slate-800"}`}
                />
                <span
                  className={`rounded-[1px] ${leadScore >= 90 ? "bg-emerald-400" : "bg-slate-800"}`}
                />
              </div>
              <div>
                <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${tier.cls}`}>
                  {tier.label}
                </span>
                <div className="mt-0.5 text-[10px] text-slate-400">{leadScore} pts</div>
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <button
              type="button"
              onClick={() => setMeddicOpen(true)}
              title="Open MEDDIC Qualification"
              className="inline-flex items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] font-semibold text-slate-200 hover:border-indigo-500/50 hover:text-white"
            >
              <ClipboardCheck className="h-3 w-3 text-indigo-400" />
              MEDDIC ({meddicFilledCount}/6)
            </button>
            {onAskCompanion && (
              <button
                type="button"
                onClick={() =>
                  onAskCompanion(
                    `Audit deal #${deal.id} (${deal.title} at ${company?.name ?? deal.company_name}) and recommend our next best move and offer lever.`
                  )
                }
                className="inline-flex items-center justify-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-600/15 px-2 py-1 text-[10px] font-semibold text-indigo-300 hover:bg-indigo-600/25"
              >
                <Sparkles className="h-3 w-3" /> AI Audit
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Interactive Chevron Stage Progress Bar */}
      <div className="space-y-2">
        <div className="grid grid-cols-5 gap-1">
          {PIPELINE_STAGES.map((st, idx) => {
            const isCompleted = idx < activeStageIdx;
            const isActive = idx === activeStageIdx;
            const label =
              st.id === "closed_won" && deal.stage === "closed_lost"
                ? "Closed Lost"
                : st.id === "closed_won" && deal.stage === "closed_won"
                  ? "Closed Won"
                  : st.label;

            const clipPath =
              idx === 0
                ? "polygon(0 0, calc(100% - 12px) 0, 100% 50%, calc(100% - 12px) 100%, 0 100%)"
                : "polygon(0 0, calc(100% - 12px) 0, 100% 50%, calc(100% - 12px) 100%, 0 100%, 12px 50%)";

            return (
              <button
                key={st.id}
                type="button"
                onClick={() => void handleStageClick(st.id)}
                style={{ clipPath }}
                className={`flex h-10 items-center justify-center px-4 text-xs font-semibold transition ${
                  isActive
                    ? deal.stage === "closed_lost"
                      ? "bg-rose-600 text-white shadow"
                      : "bg-indigo-600 text-white shadow"
                    : isCompleted
                      ? "bg-sky-500/20 text-sky-200 hover:bg-sky-500/30"
                      : "bg-slate-800/90 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                <span className="truncate">{label}</span>
              </button>
            );
          })}
        </div>

        {/* Days in Stage Pill */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 rounded-md border border-slate-800 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300">
            <Calendar className="h-3.5 w-3.5 text-slate-400" />
            <span
              className={`font-bold ${
                deal.days_since_activity >= currentStageMeta.slaDays
                  ? "text-rose-400"
                  : "text-emerald-300"
              }`}
            >
              {deal.days_since_activity}
            </span>
            <span className="text-slate-500">/ {currentStageMeta.slaDays}</span>
            <span>days in</span>
            <span className="font-semibold text-white">{currentStageMeta.label}</span>
          </div>

          {deal.stage !== "closed_lost" && (
            <button
              type="button"
              onClick={() => void handleStageClick("closed_lost")}
              className="text-[11px] text-slate-500 hover:text-rose-300"
            >
              Mark Closed Lost
            </button>
          )}
        </div>
      </div>

      {/* Two-Column Split Body: Left Details Form | Right JOGAJOG Activity Timeline */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* LEFT COLUMN: Details + Documents & Contacts */}
        <form
          onSubmit={handleSaveChanges}
          className="space-y-5 rounded-xl border border-slate-800 bg-slate-900/80 p-4 lg:col-span-7"
        >
          <div className="border-b border-slate-800 pb-2">
            <span className="border-b-2 border-indigo-500 pb-2 text-xs font-semibold text-white">
              Details
            </span>
          </div>

          {/* Company & Contact Collapsible Accordion */}
          <div className="space-y-3">
            <button
              type="button"
              onClick={() => setCompanySectionOpen((v) => !v)}
              className="flex w-full items-center justify-between text-left text-xs font-semibold text-white"
            >
              <span>Company Info ({company?.name ?? deal.company_name ?? "—"})</span>
              <ChevronRight
                className={`h-3.5 w-3.5 text-slate-400 transition ${companySectionOpen ? "rotate-90" : ""}`}
              />
            </button>
            {companySectionOpen && (
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">Company Name</label>
                  <input
                    readOnly
                    value={company?.name ?? deal.company_name ?? ""}
                    className="w-full rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-200"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">Employees</label>
                  <input
                    readOnly
                    value={company?.employee_count ?? 0}
                    className="w-full rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-200"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">Industry</label>
                  <input
                    readOnly
                    value={company?.industry ?? "—"}
                    className="w-full rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-200"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">Domain &amp; Tier</label>
                  <input
                    readOnly
                    value={company ? `${company.domain} (${company.tier.toUpperCase()})` : "—"}
                    className="w-full rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-200"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Deal Details Section */}
          <div className="space-y-3 border-t border-slate-800 pt-4">
            <h3 className="text-xs font-semibold text-white">Deal Details</h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-[11px] text-slate-400">Deal Title</label>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Amount ($)</label>
                <input
                  type="number"
                  min="0"
                  value={amount}
                  onChange={(e) => setAmount(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Deal Type</label>
                <select
                  value={dealType}
                  onChange={(e) => setDealType(e.target.value as Deal["deal_type"])}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value="project">Project</option>
                  <option value="retainer">Retainer</option>
                  <option value="discovery_sprint">Discovery Sprint</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Probability (%)</label>
                <input
                  type="number"
                  min="0"
                  max="100"
                  value={probability}
                  onChange={(e) => setProbability(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Assigned Owner</label>
                <input
                  value={owner}
                  onChange={(e) => setOwner(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Expected Close Date</label>
                <input
                  type="date"
                  value={expectedCloseDate}
                  onChange={(e) => setExpectedCloseDate(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Renewal Date</label>
                <input
                  type="date"
                  value={renewalDate}
                  onChange={(e) => setRenewalDate(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* Documents & Contacts Collapsible Accordion */}
          <div className="space-y-3 border-t border-slate-800 pt-4">
            <button
              type="button"
              onClick={() => setDocsSectionOpen((v) => !v)}
              className="flex w-full items-center justify-between text-left text-xs font-semibold text-white"
            >
              <span>
                Documents &amp; Contacts ({dealDocs.length} files{contact ? ` · ${contact.full_name}` : ""})
              </span>
              <ChevronRight
                className={`h-3.5 w-3.5 text-slate-400 transition ${docsSectionOpen ? "rotate-90" : ""}`}
              />
            </button>

            {docsSectionOpen && (
              <div className="space-y-3">
                {/* Proposal & BOQ File Uploads */}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-slate-700 bg-slate-950/70 px-3 py-2 text-xs text-slate-300 hover:border-indigo-500/50">
                    <span className="inline-flex items-center gap-2">
                      <Upload className="h-3.5 w-3.5 text-indigo-400" />
                      {uploadingDoc ? "Uploading..." : "Upload Proposal Document"}
                    </span>
                    <input
                      type="file"
                      className="hidden"
                      disabled={uploadingDoc}
                      onChange={(e) => void handleFileUpload("proposal", e)}
                    />
                  </label>

                  <label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-slate-700 bg-slate-950/70 px-3 py-2 text-xs text-slate-300 hover:border-indigo-500/50">
                    <span className="inline-flex items-center gap-2">
                      <Upload className="h-3.5 w-3.5 text-emerald-400" />
                      {uploadingDoc ? "Uploading..." : "Upload BOQ / SOW"}
                    </span>
                    <input
                      type="file"
                      className="hidden"
                      disabled={uploadingDoc}
                      onChange={(e) => void handleFileUpload("boq", e)}
                    />
                  </label>
                </div>

                {uploadStatus && <div className="text-[11px] text-emerald-300">{uploadStatus}</div>}

                {dealDocs.length > 0 && (
                  <div className="space-y-1.5">
                    {dealDocs.map((doc) => (
                      <div
                        key={doc.path}
                        className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-1.5 text-[11px] text-slate-300"
                      >
                        <span className="inline-flex items-center gap-1.5 truncate">
                          <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                          <span className="truncate">{doc.virtual_path}</span>
                        </span>
                        <span className="shrink-0 text-slate-500">{doc.size_bytes} B</span>
                      </div>
                    ))}
                  </div>
                )}

                {/* Contact Persons */}
                <div className="flex items-center justify-between pt-2">
                  <span className="text-xs font-semibold text-white">Contact Persons</span>
                  <button
                    type="button"
                    onClick={() => setModalKind("contact")}
                    className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-slate-700"
                  >
                    <Plus className="h-3 w-3" /> Add
                  </button>
                </div>
                {contact ? (
                  <div className="grid grid-cols-1 gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:grid-cols-2">
                    <div className="flex items-center gap-2 rounded-md border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-xs text-white">
                      <User className="h-3.5 w-3.5 text-slate-400" />
                      <span>{contact.full_name}</span>
                    </div>
                    <div className="rounded-md border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-xs text-slate-300">
                      {contact.job_title || "Contact"}
                    </div>
                    <div className="rounded-md border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-xs text-slate-300">
                      {contact.email}
                    </div>
                    <div className="rounded-md border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-xs text-slate-300">
                      {contact.phone || "No phone on file"}
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-500">No contact linked.</p>
                )}
              </div>
            )}
          </div>

          {/* Save Changes Footer */}
          <div className="flex items-center justify-between border-t border-slate-800 pt-4">
            <button
              type="submit"
              disabled={savingDeal}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {savingDeal ? "Saving..." : "Save Changes"}
            </button>
            {savedBanner && (
              <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-400">
                <Check className="h-3.5 w-3.5" /> Saved
              </span>
            )}
          </div>
        </form>

        {/* RIGHT COLUMN: Shared JOGAJOG Activity Timeline */}
        <div className="lg:col-span-5">
          <ActivityTimeline
            activities={activities}
            stageBadge={deal.stage.replace("_", " ")}
            emailDrafts={emailDrafts}
            onNewActivity={() => setModalKind("activity")}
            onComposeEmail={() => setModalKind("draft")}
            onChanged={async () => {
              await loadDetail(deal.id);
              await onDataChanged();
            }}
          />
        </div>
      </div>

      {/* MEDDIC Qualification Modal */}
      {meddicOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
          <div className="w-full max-w-xl rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  MEDDIC Qualification — {deal.title}
                </h3>
                <p className="text-[11px] text-slate-400">
                  Score deal qualification across all 6 B2B enterprise criteria.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setMeddicOpen(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {(
                [
                  ["metrics", "Metrics (Quantified ROI)"],
                  ["economicBuyer", "Economic Buyer"],
                  ["decisionCriteria", "Decision Criteria"],
                  ["decisionProcess", "Decision Process"],
                  ["identifyPain", "Identify Pain"],
                  ["champion", "Champion"],
                ] as const
              ).map(([field, label]) => (
                <div key={field}>
                  <label className="mb-1 block text-[11px] font-medium text-slate-300">
                    {label}
                  </label>
                  <textarea
                    rows={2}
                    value={meddic[field]}
                    onChange={(e) => setMeddic((prev) => ({ ...prev, [field]: e.target.value }))}
                    placeholder={`Enter ${label.toLowerCase()}...`}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              ))}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-3">
              {onAskCompanion ? (
                <button
                  type="button"
                  onClick={() => {
                    handleSaveMeddic();
                    onAskCompanion(
                      `Score MEDDIC qualification for deal #${deal.id} (${deal.title}) and highlight any gaps we need to close before proposal sign-off.`
                    );
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25"
                >
                  <Sparkles className="h-3.5 w-3.5" /> Ask AI to Score MEDDIC
                </button>
              ) : (
                <div />
              )}
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => setMeddicOpen(false)}
                  className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleSaveMeddic}
                  className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
                >
                  Save MEDDIC
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {modalKind && (
        <CrmFormModal
          kind={modalKind}
          companies={companies}
          contacts={contacts}
          deals={deals}
          onClose={() => setModalKind(null)}
          onSaved={async () => {
            await loadList();
            if (selectedDealId) await loadDetail(selectedDealId);
            await onDataChanged();
          }}
        />
      )}
    </div>
  );
}
