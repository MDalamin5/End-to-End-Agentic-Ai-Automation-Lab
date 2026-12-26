import { useEffect, useState } from "react";
import { CheckCircle2, FileText, Plus, RefreshCw } from "lucide-react";
import { api } from "../api/client";
import type {
  Activity,
  AuditLogItem,
  Company,
  Contact,
  Deal,
  EmailDraft,
  NavTab,
  Ticket,
  WorkspaceFileEntry,
} from "../api/types";
import { CrmFormModal, type CrmModalKind } from "./CrmFormModal";
import { DealsPipelineView } from "./DealsPipelineView";

interface CrmViewsProps {
  tab: Exclude<NavTab, "command">;
  refreshKey: number;
  onCompleteActivity: (id: number) => void;
  onDataChanged: () => Promise<void> | void;
  onAskCompanion?: (prompt: string) => void;
}

const TICKET_STATUSES: Ticket["status"][] = ["open", "in_progress", "escalated", "resolved"];

function money(n: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(n);
}

export function CrmViews({
  tab,
  refreshKey,
  onCompleteActivity,
  onDataChanged,
  onAskCompanion,
}: CrmViewsProps) {
  if (tab === "deals") {
    return (
      <DealsPipelineView
        refreshKey={refreshKey}
        onDataChanged={onDataChanged}
        onAskCompanion={onAskCompanion}
      />
    );
  }

  return (
    <CrmStandardViews
      tab={tab}
      refreshKey={refreshKey}
      onCompleteActivity={onCompleteActivity}
      onDataChanged={onDataChanged}
    />
  );
}

function CrmStandardViews({
  tab,
  refreshKey,
  onCompleteActivity,
  onDataChanged,
}: {
  tab: Exclude<NavTab, "command" | "deals">;
  refreshKey: number;
  onCompleteActivity: (id: number) => void;
  onDataChanged: () => Promise<void> | void;
}) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deals, setDeals] = useState<Deal[]>([]);
  const [companies, setCompanies] = useState<Company[]>([]);
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [activities, setActivities] = useState<Activity[]>([]);
  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [drafts, setDrafts] = useState<EmailDraft[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogItem[]>([]);
  const [workspaceFiles, setWorkspaceFiles] = useState<WorkspaceFileEntry[]>([]);
  const [selectedFile, setSelectedFile] = useState<{ path: string; content: string } | null>(null);
  const [modalKind, setModalKind] = useState<CrmModalKind | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);

    const load = async () => {
      try {
        if (tab === "companies") {
          const co = await api.getCompanies();
          if (active) setCompanies(co);
        } else if (tab === "contacts") {
          const [ct, co] = await Promise.all([api.getContacts(), api.getCompanies()]);
          if (active) {
            setContacts(ct);
            setCompanies(co);
          }
        } else if (tab === "activities") {
          const [act, d] = await Promise.all([api.getActivities(), api.getDeals()]);
          if (active) {
            setActivities(act);
            setDeals(d);
          }
        } else if (tab === "tickets") {
          const [tk, co, ct] = await Promise.all([api.getTickets(), api.getCompanies(), api.getContacts()]);
          if (active) {
            setTickets(tk);
            setCompanies(co);
            setContacts(ct);
          }
        } else if (tab === "drafts") {
          const [dr, ct, d] = await Promise.all([api.getEmailDrafts(), api.getContacts(), api.getDeals()]);
          if (active) {
            setDrafts(dr);
            setContacts(ct);
            setDeals(d);
          }
        } else if (tab === "audit") {
          const res = await api.getAuditLogs();
          if (active) setAuditLogs(res.items);
        } else if (tab === "workspace") {
          const res = await api.getWorkspaceFiles();
          if (active) setWorkspaceFiles(res.files);
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [tab, refreshKey]);

  const handleTicketStatusChange = async (ticketId: number, status: Ticket["status"]) => {
    await api.updateTicket(ticketId, { status });
    await onDataChanged();
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-16 text-sm text-slate-400">
        <RefreshCw className="mr-2 h-4 w-4 animate-spin" /> Loading {tab}...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-4 text-xs text-rose-200">
        Failed to load {tab}: {error}
      </div>
    );
  }

  const renderToolbar = (title: string, actionLabel: string, kind: CrmModalKind) => (
    <div className="mb-3 flex items-center justify-between">
      <h2 className="text-sm font-semibold text-white">{title}</h2>
      <button
        type="button"
        onClick={() => setModalKind(kind)}
        className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
      >
        <Plus className="h-3.5 w-3.5" /> {actionLabel}
      </button>
    </div>
  );

  return (
    <div>
      {tab === "companies" && (
        <>
          {renderToolbar(`Companies (${companies.length})`, "New Company", "company")}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Company</th>
                  <th className="px-4 py-3">Industry</th>
                  <th className="px-4 py-3">Tier</th>
                  <th className="px-4 py-3 text-right">ARR</th>
                  <th className="px-4 py-3 text-right">Health</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {companies.map((c) => (
                  <tr key={c.id} className="hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-medium text-white">
                      {c.name} <span className="text-slate-500">({c.domain})</span>
                    </td>
                    <td className="px-4 py-3 text-slate-300">{c.industry}</td>
                    <td className="px-4 py-3 uppercase text-slate-400">{c.tier}</td>
                    <td className="px-4 py-3 text-right text-emerald-300">{money(c.arr)}</td>
                    <td className="px-4 py-3 text-right">
                      <span
                        className={`rounded-full px-2 py-0.5 font-medium ${
                          c.health_score < 60
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {c.health_score}/100
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {tab === "contacts" && (
        <>
          {renderToolbar(`Contacts (${contacts.length})`, "New Contact", "contact")}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Name</th>
                  <th className="px-4 py-3">Title & Company</th>
                  <th className="px-4 py-3">Email</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">ICP Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {contacts.map((c) => (
                  <tr key={c.id} className="hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-medium text-white">{c.full_name}</td>
                    <td className="px-4 py-3 text-slate-300">
                      {c.job_title} • {c.company_name}
                    </td>
                    <td className="px-4 py-3 text-slate-400">{c.email}</td>
                    <td className="px-4 py-3 text-slate-300">{c.lead_status}</td>
                    <td className="px-4 py-3 text-right font-semibold text-indigo-300">
                      {c.lead_score}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {tab === "activities" && (
        <>
          {renderToolbar(`Activities (${activities.length})`, "Log Activity", "activity")}
          <div className="space-y-2">
            {activities.map((a) => (
              <div
                key={a.id}
                className="flex items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3 text-xs"
              >
                <div>
                  <div className="font-medium text-white">{a.summary}</div>
                  <div className="mt-0.5 text-slate-400">
                    {a.activity_type} • {a.entity_type} #{a.entity_id} • status:{" "}
                    <span className="text-slate-200">{a.status}</span>
                  </div>
                </div>
                {a.status !== "completed" ? (
                  <button
                    type="button"
                    onClick={() => onCompleteActivity(a.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" /> Complete
                  </button>
                ) : (
                  <span className="text-emerald-400">Done</span>
                )}
              </div>
            ))}
          </div>
        </>
      )}

      {tab === "tickets" && (
        <>
          {renderToolbar(`Support Tickets (${tickets.length})`, "New Ticket", "ticket")}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Subject</th>
                  <th className="px-4 py-3">Company</th>
                  <th className="px-4 py-3">Priority</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {tickets.map((t) => (
                  <tr key={t.id} className="hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-medium text-white">{t.subject}</td>
                    <td className="px-4 py-3 text-slate-300">{t.company_name}</td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] uppercase ${
                          t.priority === "urgent"
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {t.priority}
                      </span>
                    </td>
                    <td className="px-4 py-3">
                      <select
                        aria-label={`Status for ${t.subject}`}
                        value={t.status}
                        onChange={(e) =>
                          void handleTicketStatusChange(t.id, e.target.value as Ticket["status"])
                        }
                        className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
                      >
                        {TICKET_STATUSES.map((st) => (
                          <option key={st} value={st}>
                            {st}
                          </option>
                        ))}
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {tab === "drafts" && (
        <>
          {renderToolbar(`Email Drafts (${drafts.length})`, "New Draft", "draft")}
          <div className="space-y-3">
            {drafts.length === 0 && (
              <p className="text-xs text-slate-400">
                No email drafts yet. Create one above or ask the AI Companion to draft a follow-up!
              </p>
            )}
            {drafts.map((d) => (
              <div
                key={d.id}
                className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">{d.subject}</span>
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                    {d.status}
                  </span>
                </div>
                <div className="mt-1 text-slate-400">To: {d.to_email}</div>
                <p className="mt-2 whitespace-pre-wrap text-slate-300">{d.body}</p>
              </div>
            ))}
          </div>
        </>
      )}

      {tab === "workspace" && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="text-sm font-semibold text-white">/workspace Files</h3>
            {workspaceFiles.length === 0 ? (
              <p className="text-xs text-slate-400">
                No workspace reports saved yet. Ask the Companion to generate a revenue forecast report.
              </p>
            ) : (
              workspaceFiles.map((f) => (
                <button
                  key={f.path}
                  type="button"
                  onClick={async () => {
                    const res = await api.readWorkspaceFile(f.path);
                    setSelectedFile({ path: res.virtual_path, content: res.content });
                  }}
                  className="flex w-full items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left text-xs text-slate-200 hover:border-indigo-500/40"
                >
                  <span className="flex items-center gap-2">
                    <FileText className="h-3.5 w-3.5 text-indigo-400" />
                    {f.virtual_path}
                  </span>
                  <span className="text-slate-500">{f.size_bytes} B</span>
                </button>
              ))
            )}
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="text-sm font-semibold text-white">
              {selectedFile ? selectedFile.path : "Preview"}
            </h3>
            <pre className="mt-2 max-h-96 overflow-auto whitespace-pre-wrap font-mono text-xs text-slate-300">
              {selectedFile ? selectedFile.content : "Select a workspace file to inspect its contents."}
            </pre>
          </div>
        </div>
      )}

      {tab === "audit" && (
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
              <tr>
                <th className="px-4 py-3">Tool</th>
                <th className="px-4 py-3">Entity</th>
                <th className="px-4 py-3">Actor / Agent</th>
                <th className="px-4 py-3">HITL</th>
                <th className="px-4 py-3">Thread</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {auditLogs.map((log) => (
                <tr key={log.id} className="hover:bg-slate-800/40">
                  <td className="px-4 py-3 font-mono text-indigo-300">{log.tool_name}</td>
                  <td className="px-4 py-3 text-slate-300">
                    {log.entity_type} #{log.entity_id ?? "-"}
                  </td>
                  <td className="px-4 py-3 text-slate-400">
                    {log.actor} / {log.agent_name}
                  </td>
                  <td className="px-4 py-3 text-emerald-300">{log.hitl_decision}</td>
                  <td className="px-4 py-3 font-mono text-slate-500">{log.thread_id}</td>
                </tr>
              ))}
              {auditLogs.length === 0 && (
                <tr>
                  <td colSpan={5} className="px-4 py-6 text-center text-slate-500">
                    No audit log entries recorded yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {modalKind && (
        <CrmFormModal
          kind={modalKind}
          companies={companies}
          contacts={contacts}
          deals={deals}
          onClose={() => setModalKind(null)}
          onSaved={onDataChanged}
        />
      )}
    </div>
  );
}
