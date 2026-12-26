import { useState } from "react";
import {
  Briefcase,
  Check,
  Code2,
  Copy,
  FileText,
  ListChecks,
  Mail,
  PhoneCall,
  Send,
  Table,
} from "lucide-react";
import type { UIArtifact } from "../api/types";

interface ArtifactCardProps {
  artifact: UIArtifact;
  onAskCompanion?: (prompt: string) => void;
}

function iconFor(type: UIArtifact["type"]) {
  switch (type) {
    case "call_brief":
      return <PhoneCall className="h-4 w-4 text-emerald-400" />;
    case "email_draft":
      return <Mail className="h-4 w-4 text-sky-400" />;
    case "deal_card":
      return <Briefcase className="h-4 w-4 text-amber-400" />;
    case "table":
      return <Table className="h-4 w-4 text-violet-400" />;
    case "action_queue":
      return <ListChecks className="h-4 w-4 text-indigo-400" />;
    default:
      return <FileText className="h-4 w-4 text-slate-300" />;
  }
}

function asString(value: unknown, fallback = ""): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return fallback;
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.map((item) =>
    typeof item === "string" ? item : typeof item === "object" && item !== null ? JSON.stringify(item) : String(item)
  );
}

function formatCurrency(val: unknown): string {
  const num = typeof val === "number" ? val : Number(val);
  if (Number.isNaN(num)) return asString(val, "-");
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(num);
}

function EmailDraftView({
  data,
  onAskCompanion,
}: {
  data: Record<string, unknown>;
  onAskCompanion?: (prompt: string) => void;
}) {
  const to = asString(data.to ?? data.to_email ?? data.recipient);
  const subject = asString(data.subject, "(No subject)");
  const body = asString(data.body ?? data.content);
  const draftId = data.draft_id ?? data.id;

  return (
    <div className="space-y-2 text-xs">
      {to && (
        <div className="text-[11px] text-slate-400">
          <span className="font-medium text-slate-300">To:</span> {to}
        </div>
      )}
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 font-medium text-sky-200">
        Subject: {subject}
      </div>
      {body && (
        <div className="max-h-48 overflow-y-auto whitespace-pre-wrap rounded-lg border border-slate-800/80 bg-slate-950/70 p-2.5 text-[11px] leading-relaxed text-slate-200">
          {body}
        </div>
      )}
      {onAskCompanion && (
        <div className="flex justify-end pt-1">
          <button
            type="button"
            onClick={() =>
              onAskCompanion(
                draftId
                  ? `Send email draft #${draftId} now (request HITL approval).`
                  : `Send the drafted email "${subject}" to ${to || "the contact"} now (request HITL approval).`
              )
            }
            className="inline-flex items-center gap-1 rounded-lg bg-sky-600/20 px-2.5 py-1 text-[11px] font-medium text-sky-200 ring-1 ring-sky-500/40 hover:bg-sky-600/30"
          >
            <Send className="h-3 w-3" /> Send via HITL Approval
          </button>
        </div>
      )}
    </div>
  );
}

function DealCardView({ data }: { data: Record<string, unknown> }) {
  const dealTitle = asString(data.title ?? data.deal_title ?? data.name, "Deal");
  const company = asString(data.company ?? data.company_name);
  const stage = asString(data.stage, "unknown");
  const dealType = asString(data.deal_type ?? data.type);
  const amount = data.amount ?? data.value;
  const silentDays = data.days_since_activity ?? data.days_silent;
  const offer = asString(data.recommended_offer ?? data.offer);
  const nextStep = asString(data.next_step ?? data.coaching_notes);

  return (
    <div className="space-y-2 text-xs">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="font-semibold text-white">{dealTitle}</div>
          {company && <div className="text-[11px] text-slate-400">{company}</div>}
        </div>
        {amount !== undefined && (
          <div className="rounded-lg bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-300">
            {formatCurrency(amount)}
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-1.5 text-[10px]">
        <span className="rounded-full bg-slate-800 px-2 py-0.5 uppercase tracking-wide text-slate-200">
          {stage.replace("_", " ")}
        </span>
        {dealType && (
          <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 text-indigo-300">
            {dealType.replace("_", " ")}
          </span>
        )}
        {silentDays !== undefined && (
          <span
            className={`rounded-full px-2 py-0.5 ${
              Number(silentDays) >= 5
                ? "bg-amber-500/20 text-amber-300"
                : "bg-slate-800 text-slate-300"
            }`}
          >
            {String(silentDays)}d silent
          </span>
        )}
      </div>

      {offer && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 text-[11px] text-amber-200">
          <span className="font-semibold">Offer Lever:</span> {offer}
        </div>
      )}
      {nextStep && (
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2 text-[11px] text-slate-300">
          <span className="font-semibold text-white">Next Step:</span> {nextStep}
        </div>
      )}
    </div>
  );
}

function CallBriefView({ data }: { data: Record<string, unknown> }) {
  const contact = asString(data.contact ?? data.contact_name ?? data.who);
  const goal = asString(data.goal ?? data.objective);
  const offer = asString(data.recommended_offer ?? data.offer_lever ?? data.offer);
  const talkingPoints = asStringArray(data.talking_points ?? data.bullets ?? data.questions);
  const risks = asStringArray(data.risks ?? data.objections);

  return (
    <div className="space-y-2 text-xs">
      {contact && (
        <div className="text-[11px] text-slate-300">
          <span className="font-semibold text-white">Contact:</span> {contact}
        </div>
      )}
      {goal && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2 text-[11px] text-emerald-200">
          <span className="font-semibold">Goal:</span> {goal}
        </div>
      )}
      {talkingPoints.length > 0 && (
        <div>
          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Talking Points
          </div>
          <ul className="list-disc space-y-1 pl-4 text-[11px] text-slate-200">
            {talkingPoints.map((pt, i) => (
              <li key={i}>{pt}</li>
            ))}
          </ul>
        </div>
      )}
      {risks.length > 0 && (
        <div>
          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-rose-300">
            Watch-outs / Objections
          </div>
          <ul className="list-disc space-y-1 pl-4 text-[11px] text-rose-200/90">
            {risks.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>
      )}
      {offer && (
        <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/10 p-2 text-[11px] text-indigo-200">
          <span className="font-semibold">Recommended Offer:</span> {offer}
        </div>
      )}
    </div>
  );
}

function TableView({ data }: { data: Record<string, unknown> }) {
  const rawColumns = Array.isArray(data.columns) ? data.columns.map(String) : [];
  const rawRows = Array.isArray(data.rows) ? data.rows : [];

  if (rawRows.length === 0) {
    return <p className="text-[11px] text-slate-400">No rows in table.</p>;
  }

  const isObjectRows = typeof rawRows[0] === "object" && rawRows[0] !== null && !Array.isArray(rawRows[0]);
  const columns =
    rawColumns.length > 0
      ? rawColumns
      : isObjectRows
        ? Object.keys(rawRows[0] as Record<string, unknown>)
        : [];

  return (
    <div className="max-h-56 overflow-auto rounded-lg border border-slate-800">
      <table className="w-full text-left text-[11px]">
        {columns.length > 0 && (
          <thead className="sticky top-0 bg-slate-900 text-slate-400">
            <tr>
              {columns.map((col) => (
                <th key={col} className="px-2.5 py-1.5 font-medium capitalize">
                  {col.replace(/_/g, " ")}
                </th>
              ))}
            </tr>
          </thead>
        )}
        <tbody className="divide-y divide-slate-800/70">
          {rawRows.map((row, idx) => {
            const cells = Array.isArray(row)
              ? row
              : isObjectRows
                ? columns.map((c) => (row as Record<string, unknown>)[c])
                : [row];
            return (
              <tr key={idx} className="hover:bg-slate-900/50">
                {cells.map((cell, cIdx) => (
                  <td key={cIdx} className="px-2.5 py-1.5 text-slate-200">
                    {typeof cell === "object" && cell !== null ? JSON.stringify(cell) : asString(cell, "-")}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function ActionQueueView({ data }: { data: Record<string, unknown> }) {
  const items = Array.isArray(data.items)
    ? data.items
    : Array.isArray(data.actions)
      ? data.actions
      : [];

  if (items.length === 0) {
    return (
      <pre className="max-h-48 overflow-auto whitespace-pre-wrap font-mono text-[11px] text-slate-300">
        {JSON.stringify(data, null, 2)}
      </pre>
    );
  }

  return (
    <div className="space-y-1.5">
      {items.map((item, idx) => {
        const obj = (typeof item === "object" && item !== null ? item : { title: String(item) }) as Record<
          string,
          unknown
        >;
        const priority = asString(obj.priority, "medium");
        const horizon = asString(obj.horizon);
        return (
          <div
            key={idx}
            className="rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-[11px]"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-white">
                {asString(obj.title ?? obj.action, `Action #${idx + 1}`)}
              </span>
              <div className="flex items-center gap-1">
                {horizon && (
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] uppercase text-indigo-300">
                    {horizon}
                  </span>
                )}
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] uppercase ${
                    priority === "critical"
                      ? "bg-rose-500/20 text-rose-300"
                      : priority === "high"
                        ? "bg-amber-500/20 text-amber-300"
                        : "bg-slate-800 text-slate-300"
                  }`}
                >
                  {priority}
                </span>
              </div>
            </div>
            {Boolean(obj.rationale) && (
              <p className="mt-1 text-slate-400">{asString(obj.rationale)}</p>
            )}
          </div>
        );
      })}
    </div>
  );
}

function MarkdownReportView({ data }: { data: Record<string, unknown> }) {
  const path = asString(data.path ?? data.virtual_path ?? data.file_path);
  const content = asString(data.markdown ?? data.content ?? data.summary);
  const lines = content ? content.split("\n") : [];

  return (
    <div className="space-y-2 text-xs">
      {path && (
        <div className="inline-flex items-center gap-1.5 rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-indigo-300">
          <FileText className="h-3 w-3" /> {path}
        </div>
      )}
      {lines.length > 0 ? (
        <div className="max-h-56 space-y-1 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-[11px] leading-relaxed text-slate-200">
          {lines.map((line, i) => {
            if (line.startsWith("### ")) {
              return (
                <h5 key={i} className="pt-1 font-semibold text-indigo-300">
                  {line.slice(4)}
                </h5>
              );
            }
            if (line.startsWith("## ")) {
              return (
                <h4 key={i} className="pt-1 text-xs font-semibold text-white">
                  {line.slice(3)}
                </h4>
              );
            }
            if (line.startsWith("# ")) {
              return (
                <h3 key={i} className="text-xs font-bold text-white">
                  {line.slice(2)}
                </h3>
              );
            }
            if (line.startsWith("- ") || line.startsWith("* ")) {
              return (
                <div key={i} className="pl-2 text-slate-300">
                  • {line.slice(2)}
                </div>
              );
            }
            if (!line.trim()) return <div key={i} className="h-1" />;
            return (
              <p key={i} className="text-slate-300">
                {line}
              </p>
            );
          })}
        </div>
      ) : (
        <pre className="max-h-48 overflow-auto whitespace-pre-wrap font-mono text-[11px] text-slate-300">
          {JSON.stringify(data, null, 2)}
        </pre>
      )}
    </div>
  );
}

export function ArtifactCard({ artifact, onAskCompanion }: ArtifactCardProps) {
  const [showRaw, setShowRaw] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(artifact.data, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable in non-HTTPS/test contexts
    }
  };

  return (
    <div className="mt-2.5 rounded-xl border border-indigo-500/30 bg-slate-950/90 p-3">
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-white">
          {iconFor(artifact.type)}
          <span>{artifact.title}</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-slate-300">
            {artifact.type.replace("_", " ")}
          </span>
          <button
            type="button"
            onClick={() => setShowRaw((v) => !v)}
            title="Toggle raw JSON"
            className={`rounded p-1 transition ${
              showRaw
                ? "bg-indigo-600/30 text-indigo-300"
                : "text-slate-400 hover:bg-slate-800 hover:text-white"
            }`}
          >
            <Code2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={handleCopy}
            title="Copy JSON"
            className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-white"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>

      <div className="mt-2.5">
        {showRaw ? (
          <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-slate-300">
            {JSON.stringify(artifact.data, null, 2)}
          </pre>
        ) : artifact.type === "email_draft" ? (
          <EmailDraftView data={artifact.data} onAskCompanion={onAskCompanion} />
        ) : artifact.type === "deal_card" ? (
          <DealCardView data={artifact.data} />
        ) : artifact.type === "call_brief" ? (
          <CallBriefView data={artifact.data} />
        ) : artifact.type === "table" ? (
          <TableView data={artifact.data} />
        ) : artifact.type === "action_queue" ? (
          <ActionQueueView data={artifact.data} />
        ) : (
          <MarkdownReportView data={artifact.data} />
        )}
      </div>
    </div>
  );
}
